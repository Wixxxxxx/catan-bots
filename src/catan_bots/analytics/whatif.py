"""What if: play one position out many times after each candidate move.

For key moments of recorded games, rebuild the exact position by replaying
the game from its seed, take the moves the policy rated highest (plus the
move actually made), and for each candidate play the rest of the game out
many times with the policy in every seat. The share of playouts the player
wins after each candidate is a controlled comparison from the identical
position: the policy's own answer to "what should I do here".

Playouts of a position share their seeds across candidates (common random
numbers): playout `i` of every candidate gets the same fresh dice stream,
reshuffled development deck and move sampling, so differences between
candidates come from the move, not from luck. Each playout starts from the
true position, hidden cards included.

Positions are chosen from a game's replay (see `dynamics`): each player's
first settlement, the biggest swings that were choices (not dice or
discards), and the decisive moment (or, when dice or the game's final,
winning move decided it, the winner's last choice before it). The final
move is never analysed: every alternative wins on the spot too.
"""

import copy
import json
import multiprocessing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from catanatron import ActionType

from catan_bots.analytics.recorder import GameRecorder, StepResult, node_pips
from catan_bots.analytics.simulation import seed_game
from catan_bots.analytics.timeline import MAJOR
from catan_bots.envs import CatanAECEnv
from catan_bots.training.agents import PolicyAgent
from catan_bots.training.architectures import policy_from_snapshot
from catan_bots.training.evaluator import wilson_interval
from catan_bots.training.league import load_snapshot
from catan_bots.training.policy import ActorCritic

CHOICE_KINDS = {
    "settlement",
    "city",
    "road",
    "buy_dev",
    "knight",
    "monopoly",
    "year_of_plenty",
    "road_building",
    "robber",
    "bank_trade",
    "player_trade",
}
CLEAR = 3.0
"""Standard errors a candidate must lead the actual move by to count as clearly better."""
RESOURCE_NAMES = {
    "WOOD": "Wood",
    "BRICK": "Brick",
    "SHEEP": "Sheep",
    "WHEAT": "Wheat",
    "ORE": "Ore",
}


@dataclass(frozen=True)
class Position:
    """A decision in a recorded game, to analyse.

    Attributes:
        game: Game id.
        seed: Game seed.
        seq: Event index of the move actually made there.
        step: Number of decisions before it in the game.
        turn: Game turn.
        seat: The seat deciding there (play order). For a completed trade
            this can be the responder whose answer closed it.
        reason: Why it was chosen: `"opening"`, `"swing"` or `"decisive"`.
    """

    game: int
    seed: int
    seq: int
    step: int
    turn: int
    seat: int
    reason: str


@dataclass(frozen=True)
class Candidate:
    """One move to play out from a position.

    Attributes:
        position: Where it is played.
        action: Action-table index.
        label: The move in words.
        kind: Action type name.
        node: Intersection it builds on, or -1.
        edge: Road it builds (`"a-b"`), or `""`.
        tile: Tile the robber moves to (`"x,y,z"`), or `""`.
        prior: The policy's probability of choosing it.
        actual: Whether it was the move made in the game.
    """

    position: Position
    action: int
    label: str
    kind: str
    node: int
    edge: str
    tile: str
    prior: float
    actual: bool


@dataclass(frozen=True)
class PlayoutTask:
    """Playouts of one candidate, for one worker.

    Attributes:
        candidate: The move.
        seeds: One seed per playout.
    """

    candidate: Candidate
    seeds: tuple[int, ...]


# ---------- choosing and locating positions ----------


def select_positions(replay: dict[str, Any], swings: int = 5) -> list[tuple[int, str]]:
    """Pick the events of a replayed game worth asking "what if" about.

    Args:
        replay: One replay from `DynamicsBuilder.replays`.
        swings: How many of the biggest choice swings to include.

    Returns:
        `(event seq, reason)` pairs, without repeats, in game order.
    """
    events = replay["events"]
    chosen: dict[int, str] = {}
    seen_seats: set[int] = set()
    for e in events:
        if (
            e["kind"] == "settlement"
            and e.get("initial")
            and e["seat"] not in seen_seats
        ):
            seen_seats.add(e["seat"])
            chosen[e["seq"]] = "opening"
    choices = [e for e in events if e["kind"] in CHOICE_KINDS and not e.get("initial")]
    for e in sorted(choices, key=lambda e: -e["moved"])[:swings]:
        chosen.setdefault(e["seq"], "swing")
    last = events[-1]["seq"]
    decisive = events[replay["decisive"]]
    playable = decisive["kind"] in CHOICE_KINDS and not decisive.get("free")
    if playable and decisive["seq"] != last:
        chosen[decisive["seq"]] = "decisive"
    else:
        before = [
            e
            for e in choices
            if e["seat"] == replay["winner"]
            and e["seq"] < decisive["seq"]
            and e["seq"] != last
        ]
        if before:
            chosen[before[-1]["seq"]] = "decisive"
    return sorted((seq, reason) for seq, reason in chosen.items() if seq != last)


class _Locator:
    """A recorder watcher noting the decision index of every event."""

    def __init__(self) -> None:
        """Start empty."""
        self.steps: list[int] = []
        self._decisions = 0

    def start(self, env: CatanAECEnv, game_id: int) -> None:
        """Reset for a game.

        Args:
            env: The environment.
            game_id: Unused.
        """
        self.steps, self._decisions = [], 0

    def after_step(self, env: CatanAECEnv, step: StepResult) -> None:
        """Count the decision, and note it if it made an event.

        Args:
            env: The environment.
            step: What the step did.
        """
        decision = self._decisions
        self._decisions += 1
        is_event = (step.action is None and step.trade is not None) or (
            step.action is not None and step.action.action_type in MAJOR
        )
        if is_event:
            self.steps.append(decision)

    def finish(self, env: CatanAECEnv) -> dict[str, list[dict[str, Any]]]:
        """Add no tables.

        Args:
            env: The environment.

        Returns:
            Nothing.
        """
        return {}


def locate(policy: ActorCritic, env: CatanAECEnv, game: int, seed: int) -> list[int]:
    """Replay a game and find the decision index of each event.

    Args:
        policy: The policy that played every seat.
        env: An environment to replay in.
        game: Game id.
        seed: Game seed.

    Returns:
        Decision index per event seq.
    """
    locator = _Locator()
    agents = {a: PolicyAgent(policy) for a in env.possible_agents}
    seed_game(seed)
    GameRecorder(env, (locator,)).play(
        agents, dict.fromkeys(env.possible_agents, ""), seed, game
    )
    return locator.steps


def replay_to(policy: ActorCritic, env: CatanAECEnv, seed: int, step: int) -> str:
    """Replay a game up to a decision, leaving the environment there.

    Replays exactly as `simulation` plays: players built, then the game
    seeded, then the environment reset.

    Args:
        policy: The policy that played every seat.
        env: The environment; reset and stepped in place.
        seed: Game seed.
        step: Decisions to make before stopping.

    Returns:
        The agent about to decide.

    Raises:
        ValueError: If the game ends before that decision.
    """
    agents = {a: PolicyAgent(policy) for a in env.possible_agents}
    seed_game(seed)
    env.reset(seed=seed)
    made = 0
    for agent in env.agent_iter():
        observation, _, terminated, truncated, _ = env.last()
        if terminated or truncated:
            env.step(None)
            continue
        if made == step:
            return agent
        env.step(agents[agent].act(env, agent, observation))
        made += 1
    raise ValueError(f"The game ended before decision {step}.")


# ---------- candidates ----------


def candidates(
    policy: ActorCritic,
    env: CatanAECEnv,
    agent: str,
    position: Position,
    actual: int,
    top: int = 5,
) -> list[Candidate]:
    """The moves to compare at a position: the policy's favourites and the actual one.

    Args:
        policy: The policy.
        env: The environment at the position.
        agent: The deciding agent.
        position: The position.
        actual: The action index actually chosen.
        top: How many of the policy's most likely legal moves to take.

    Returns:
        Candidates, most likely first, the actual move included.
    """
    observation = env.observe(agent)
    mask = torch.from_numpy(observation["action_mask"].astype(bool)).unsqueeze(0)
    with torch.no_grad():
        dist, _ = policy.distribution(
            torch.from_numpy(observation["observation"]).unsqueeze(0), mask
        )
    probs = dist.probs[0].numpy()
    legal = np.flatnonzero(observation["action_mask"])
    ranked = sorted(legal, key=lambda i: -probs[i])[:top]
    if actual not in ranked:
        ranked.append(actual)
    return [
        Candidate(
            position=position,
            action=int(i),
            prior=float(probs[i]),
            actual=int(i) == actual,
            **describe(env, int(i), position.seat),
        )
        for i in ranked
    ]


def describe(env: CatanAECEnv, index: int, seat: int) -> dict[str, Any]:
    """Put an action-table entry in words, with where it happens on the board.

    Args:
        env: The environment (for the board and seating).
        index: Action-table index.
        seat: The deciding seat.

    Returns:
        `label`, `kind`, `node`, `edge` and `tile`.
    """
    key = env.table.keys[index]
    kind = key[0].name if isinstance(key[0], ActionType) else str(key[0])
    out = {
        "kind": kind,
        "node": -1,
        "edge": "",
        "tile": "",
        "label": kind.replace("_", " ").title(),
    }
    catan_map = env.game.state.board.map
    colors = env.game.state.colors
    name = lambda offset: colors[(seat + offset) % len(colors)].value.title()
    if kind in ("BUILD_SETTLEMENT", "BUILD_CITY"):
        node = key[1]
        around = [t for t in catan_map.adjacent_tiles[node] if t.resource]
        spot = " · ".join(f"{RESOURCE_NAMES[t.resource]} {t.number}" for t in around)
        pips = sum(node_pips(catan_map, node).values())
        word = "Settlement" if kind == "BUILD_SETTLEMENT" else "City"
        out.update(node=node, label=f"{word} on {spot} ({pips} pips)")
    elif kind == "BUILD_ROAD":
        a, b = key[1]
        out.update(
            edge=f"{min(a, b)}-{max(a, b)}", label=f"Road {min(a, b)}–{max(a, b)}"
        )
    elif kind == "MOVE_ROBBER":
        coordinate, offset = key[1], key[2]
        tile = catan_map.land_tiles[coordinate]
        where = f"{RESOURCE_NAMES.get(tile.resource, 'Desert')}{f' {tile.number}' if tile.number else ''}"
        victim = f", rob {name(offset)}" if offset else ", rob nobody"
        out.update(
            tile=",".join(map(str, coordinate)), label=f"Robber to {where}{victim}"
        )
    elif kind == "MARITIME_TRADE":
        out["label"] = (
            f"Bank: {key[2]} {RESOURCE_NAMES[key[1]]} → 1 {RESOURCE_NAMES[key[3]]}"
        )
    elif kind == "PROPOSE_TRADE":
        give = " + ".join(RESOURCE_NAMES[r] for r in key[1])
        want = " + ".join(RESOURCE_NAMES[r] for r in key[2])
        out["label"] = f"Offer {give} for {want}"
    elif kind == "CONFIRM_TRADE":
        out["label"] = f"Trade with {name(key[1])}"
    elif kind == "PLAY_YEAR_OF_PLENTY":
        out["label"] = "Year of Plenty: " + " + ".join(
            RESOURCE_NAMES[r] for r in key[1]
        )
    elif kind == "PLAY_MONOPOLY":
        out["label"] = f"Monopoly on {RESOURCE_NAMES[key[1]]}"
    elif kind == "DISCARD_CARD":
        out["label"] = f"Discard {RESOURCE_NAMES[key[1]]}"
    else:
        out["label"] = {
            "END_TURN": "End turn",
            "ROLL": "Roll the dice",
            "BUY_DEVELOPMENT_CARD": "Buy a development card",
            "PLAY_KNIGHT_CARD": "Play a knight",
            "PLAY_ROAD_BUILDING": "Play Road Building",
            "ACCEPT_TRADE": "Accept the offer",
            "REJECT_TRADE": "Refuse the offer",
            "CANCEL_TRADE": "Cancel the offer",
        }.get(kind, out["label"])
    return out


# ---------- playouts ----------


def playout(policy: ActorCritic, env: CatanAECEnv, action: int, seed: int) -> int:
    """Play a position out once after a forced move.

    Args:
        policy: The policy that plays every seat.
        env: The environment at the position; it is copied, not changed.
        action: The move to make first.
        seed: Seeds the dice, the development deck order and move sampling.

    Returns:
        The winning seat, or -1 if the game hit the turn limit.
    """
    branch = copy.deepcopy(env)
    branch.reseed(seed)
    seed_game(seed)
    agents = {a: PolicyAgent(policy) for a in branch.possible_agents}
    branch.step(action)
    for agent in branch.agent_iter():
        observation, _, terminated, truncated, _ = branch.last()
        if terminated or truncated:
            branch.step(None)
            continue
        branch.step(agents[agent].act(branch, agent, observation))
    winner = branch.game.winning_color()
    return branch.game.state.colors.index(winner) if winner is not None else -1


@dataclass
class _Worker:
    """Per-process state: the policy, an environment and the last position.

    Attributes:
        policy: The policy.
        env: Environment for replays.
        key: `(seed, step)` of the cached position.
        cached: The environment at that position.
    """

    policy: ActorCritic
    env: CatanAECEnv
    key: tuple[int, int] = (-1, -1)
    cached: CatanAECEnv | None = None


_WORKER: _Worker | None = None


def _init(policy_path: str, turn_limit: int) -> None:
    """Load the policy in a worker process.

    Args:
        policy_path: Policy file.
        turn_limit: Turns after which a game is truncated.
    """
    global _WORKER
    torch.set_num_threads(1)
    _WORKER = _Worker(
        policy_from_snapshot(load_snapshot(policy_path)),
        CatanAECEnv(turn_limit=turn_limit),
    )


def _run(task: PlayoutTask) -> tuple[PlayoutTask, list[int]]:
    """Play one task's playouts in a worker.

    Args:
        task: The candidate and seeds.

    Returns:
        The task and the winning seat of each playout.
    """
    worker = _WORKER
    position = task.candidate.position
    key = (position.seed, position.step)
    if worker.key != key:
        replay_to(worker.policy, worker.env, position.seed, position.step)
        worker.cached = copy.deepcopy(worker.env)
        worker.key = key
    return task, [
        playout(worker.policy, worker.cached, task.candidate.action, seed)
        for seed in task.seeds
    ]


@dataclass(frozen=True)
class WhatIfConfig:
    """What to analyse.

    Attributes:
        policy: Policy file that played the games and plays the playouts.
        playouts: Playouts per candidate.
        top: The policy's most likely moves to compare, besides the actual one.
        swings: Biggest choice swings to analyse per game.
        workers: Worker processes.
        batch: Playouts per task.
        turn_limit: Turns after which a game is truncated.
    """

    policy: str
    playouts: int = 256
    top: int = 5
    swings: int = 5
    workers: int = 8
    batch: int = 32
    turn_limit: int = 1000


def plan(
    config: WhatIfConfig, replays: list[dict[str, Any]], seeds: dict[int, int]
) -> list[Candidate]:
    """Choose positions in each replay and the candidates at each.

    Args:
        config: The analysis settings.
        replays: Replays from `DynamicsBuilder.replays`.
        seeds: Seed of each game.

    Returns:
        Every candidate to play out.
    """
    policy = policy_from_snapshot(load_snapshot(config.policy))
    env = CatanAECEnv(turn_limit=config.turn_limit)
    out: list[Candidate] = []
    for replay in replays:
        game = replay["game"]
        steps = locate(policy, env, game, seeds[game])
        for seq, reason in select_positions(replay, config.swings):
            event = replay["events"][seq]
            agent = replay_to(policy, env, seeds[game], steps[seq])
            seat = env.game.state.colors.index(env.color_of(agent))
            position = Position(
                game, seeds[game], seq, steps[seq], event["turn"], seat, reason
            )
            actual = PolicyAgent(policy).act(env, agent, env.observe(agent))
            _check(env, actual, seat, event)
            out += candidates(policy, env, agent, position, actual, config.top)
    return out


def _check(env: CatanAECEnv, actual: int, seat: int, event: dict[str, Any]) -> None:
    """Make sure the replay reached the recorded decision.

    Replaying seeds move sampling exactly as the game did, so sampling at
    the position returns the recorded move; a mismatch means the replay
    drifted from the recording.

    Args:
        env: The environment at the position.
        actual: The move sampled there.
        seat: The deciding seat.
        event: The recorded event.

    Raises:
        RuntimeError: If the move does not match the event.
    """
    move = describe(env, actual, seat)
    expected = {
        "settlement": "BUILD_SETTLEMENT",
        "city": "BUILD_CITY",
        "road": "BUILD_ROAD",
        "buy_dev": "BUY_DEVELOPMENT_CARD",
        "knight": "PLAY_KNIGHT_CARD",
        "monopoly": "PLAY_MONOPOLY",
        "year_of_plenty": "PLAY_YEAR_OF_PLENTY",
        "road_building": "PLAY_ROAD_BUILDING",
        "robber": "MOVE_ROBBER",
        "bank_trade": "MARITIME_TRADE",
    }.get(event["kind"])
    same_place = event.get("node", -1) in (-1, move["node"]) and event.get(
        "edge", ""
    ) in ("", move["edge"])
    if expected is not None and (move["kind"] != expected or not same_place):
        raise RuntimeError(
            f"Replay of game event {event['seq']} drifted: recorded {event['kind']}, "
            f"replayed {move['label']}."
        )


def run(
    config: WhatIfConfig,
    replays: list[dict[str, Any]],
    seeds: dict[int, int],
    output: Path,
) -> pl.DataFrame:
    """Play out every candidate in parallel and save the results.

    Args:
        config: The analysis settings.
        replays: Replays to analyse.
        seeds: Seed of each game.
        output: Directory for `whatif.parquet`.

    Returns:
        One row per candidate (see `_row`).
    """
    todo = plan(config, replays, seeds)
    tasks = [
        PlayoutTask(
            c,
            tuple(
                _seed(c.position, i)
                for i in range(start, min(start + config.batch, config.playouts))
            ),
        )
        for c in todo
        for start in range(0, config.playouts, config.batch)
    ]
    outcomes: dict[tuple[int, int, int], list[int]] = {}
    context = multiprocessing.get_context("spawn")
    with context.Pool(
        config.workers, _init, (config.policy, config.turn_limit)
    ) as pool:
        for done, (task, winners) in enumerate(
            pool.imap_unordered(_run, tasks, chunksize=1)
        ):
            c = task.candidate
            outcomes.setdefault((c.position.game, c.position.seq, c.action), []).extend(
                zip(task.seeds, winners)
            )
            if done % 200 == 0:
                print(f"{done}/{len(tasks)} tasks", flush=True)
    rows = [
        _row(c, outcomes[(c.position.game, c.position.seq, c.action)]) for c in todo
    ]
    frame = pl.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(output / "whatif.parquet")
    (output / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    return frame


def _seed(position: Position, index: int) -> int:
    """The seed of playout `index` from a position, shared by its candidates.

    Args:
        position: The position.
        index: Playout number.

    Returns:
        A seed.
    """
    return (position.seed * 1_000_003 + position.seq * 10_007 + index) % (1 << 31)


def _row(candidate: Candidate, results: list[tuple[int, int]]) -> dict[str, Any]:
    """Describe one candidate's playouts.

    Args:
        candidate: The move.
        results: `(seed, winning seat)` per playout.

    Returns:
        The candidate's fields, and `outcomes` (1 if the deciding seat won)
        ordered by seed so candidates of a position pair up.
    """
    seat = candidate.position.seat
    ordered = [w for _, w in sorted(results)]
    return {
        **asdict(candidate.position),
        **{k: v for k, v in asdict(candidate).items() if k != "position"},
        "outcomes": [int(w == seat) for w in ordered],
        "truncated": sum(w < 0 for w in ordered),
    }


# ---------- results ----------


def paired(outcomes: list[int], baseline: list[int]) -> tuple[float, float]:
    """Mean and standard error of a candidate's advantage over a baseline.

    Both lists hold one result per shared seed, so differences are paired.

    Args:
        outcomes: The candidate's wins (1) and losses (0), by seed.
        baseline: The baseline's, by the same seeds.

    Returns:
        Mean difference and its standard error.
    """
    d = np.asarray(outcomes, dtype=float) - np.asarray(baseline, dtype=float)
    if len(d) < 2:
        return float(d.mean()) if len(d) else 0.0, 0.0
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def summarize(
    frame: pl.DataFrame,
) -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any]]:
    """Turn playout results into per-game positions and an overall summary.

    A candidate is clearly better than the actual move when its paired
    advantage exceeds `CLEAR` standard errors. With four or five candidates
    per position, a two-error bar flags about 9% of positions by chance
    alone; three errors flag fewer than 1%.

    Args:
        frame: The `whatif.parquet` table.

    Returns:
        Positions by game (each with its candidates, best first) and the
        summary: how often the actual move was best or clearly beaten, the
        mean gain left on the table, whether the policy's favourite was
        best, results by reason and by kind of move, and the biggest missed
        chances.
    """
    by_game: dict[int, list[dict[str, Any]]] = {}
    positions = []
    for (game, seq), group in frame.sort("prior", descending=True).group_by(
        ["game", "seq"], maintain_order=True
    ):
        rows = group.to_dicts()
        actual = next(r for r in rows if r["actual"])
        entries = []
        for r in rows:
            wins = np.asarray(r["outcomes"])
            diff, se = paired(r["outcomes"], actual["outcomes"])
            low, high = _wilson(int(wins.sum()), len(wins))
            entries.append(
                {
                    "label": r["label"],
                    "kind": r["kind"],
                    "node": r["node"],
                    "edge": r["edge"],
                    "tile": r["tile"],
                    "prior": round(r["prior"], 4),
                    "actual": r["actual"],
                    "n": len(wins),
                    "win": round(float(wins.mean()), 4),
                    "low": round(low, 4),
                    "high": round(high, 4),
                    "diff": round(diff, 4),
                    "diff_se": round(se, 4),
                }
            )
        entries.sort(key=lambda e: -e["win"])
        best = entries[0]
        clearly = [
            e for e in entries if not e["actual"] and e["diff"] > CLEAR * e["diff_se"]
        ]
        position = {
            "seq": seq,
            "turn": actual["turn"],
            "seat": actual["seat"],
            "reason": actual["reason"],
            "actual_kind": actual["kind"],
            "candidates": entries,
            "actual_best": best["actual"],
            "clearly_better": len(clearly) > 0,
            "gain": max([e["diff"] for e in entries] + [0.0]),
            "favourite_best": max(entries, key=lambda e: e["prior"]) is best,
        }
        by_game.setdefault(game, []).append(position)
        positions.append({"game": game, **position})
    return by_game, _summary(positions)


def _summary(positions: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate the analysed positions.

    Args:
        positions: One dict per position, from `summarize`.

    Returns:
        See `summarize`.
    """
    if not positions:
        return {"positions": 0}
    table = pl.DataFrame(
        [
            {
                k: p[k]
                for k in (
                    "game",
                    "seq",
                    "turn",
                    "seat",
                    "reason",
                    "actual_kind",
                    "actual_best",
                    "clearly_better",
                    "gain",
                    "favourite_best",
                )
            }
            for p in positions
        ]
    )

    missed = sorted(
        (p for p in positions if p["clearly_better"]), key=lambda p: -p["gain"]
    )[:10]
    return {
        "positions": len(positions),
        "playouts": int(positions[0]["candidates"][0]["n"]),
        "actual_best": float(table["actual_best"].mean()),
        "clearly_better": float(table["clearly_better"].mean()),
        "mean_gain": float(table["gain"].mean()),
        "gain_when_clear": float(
            table.filter(pl.col("clearly_better"))["gain"].mean() or 0.0
        ),
        "favourite_best": float(table["favourite_best"].mean()),
        "by_reason": _group(table, "reason"),
        "by_kind": _group(table, "actual_kind"),
        "missed": [
            {
                "game": p["game"],
                "seq": p["seq"],
                "turn": p["turn"],
                "seat": p["seat"],
                "reason": p["reason"],
                "actual": next(c["label"] for c in p["candidates"] if c["actual"]),
                "best": p["candidates"][0]["label"],
                "gain": p["gain"],
                "se": next(
                    c["diff_se"] for c in p["candidates"] if c["diff"] == p["gain"]
                ),
            }
            for p in missed
        ],
    }


def _group(table: pl.DataFrame, key: str) -> list[dict[str, Any]]:
    """Position results grouped by one column.

    Args:
        table: One row per position.
        key: Column to group by.

    Returns:
        Per group: count, share where the actual move was best, share where
        a clearly better move existed, and the mean gain left.
    """
    return list(
        table.group_by(key)
        .agg(
            n=pl.len(),
            actual_best=pl.col("actual_best").mean(),
            clearly_better=pl.col("clearly_better").mean(),
            gain=pl.col("gain").mean(),
        )
        .sort("n", descending=True)
        .iter_rows(named=True)
    )


def _wilson(wins: int, games: int) -> tuple[float, float]:
    """95% Wilson interval of a win rate.

    Args:
        wins: Wins.
        games: Games.

    Returns:
        Low and high bounds.
    """
    return wilson_interval(wins, games) if games else (0.0, 0.0)
