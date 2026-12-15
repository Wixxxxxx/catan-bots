"""Record a game as a timeline of win estimates, events and positions.

`TimelineWatcher` plugs into `GameRecorder` and asks a policy's value head,
from every seat's point of view, how the game stands:

- after every meaningful event (opening placements, rolls, builds, trades,
  development cards, robber moves, discards), giving one `events` row with
  all four seats' values before and after;
- at the start of every turn, giving one `snapshots` row per seat with its
  value and position (victory points, cards, production so far, buildings,
  road and army);
- and, for the player whose turn it is, the value with one more card of
  each resource in hand: what the network thinks each resource is worth at
  that moment (`shadow_<resource>`).

Raw values are the network's estimates of its shaped, discounted return,
not probabilities; `dynamics.WinCalibration` maps them to win
probabilities using the outcomes. A "before" value is the value at the
previous evaluation, so an event's change also includes any minor steps
since (trade offers, declines, ending a turn).
"""

from typing import Any

import numpy as np
import torch
from catanatron import Color
from catanatron.models.enums import ActionType
from catanatron.state_functions import player_key

from catan_bots.analytics.recorder import (
    DEV_CARDS,
    RESOURCES,
    StepResult,
    node_pips,
)
from catan_bots.envs import CatanAECEnv
from catan_bots.training.policy import ActorCritic

MAJOR = {
    ActionType.ROLL: "roll",
    ActionType.BUILD_SETTLEMENT: "settlement",
    ActionType.BUILD_CITY: "city",
    ActionType.BUILD_ROAD: "road",
    ActionType.BUY_DEVELOPMENT_CARD: "buy_dev",
    ActionType.PLAY_KNIGHT_CARD: "knight",
    ActionType.PLAY_MONOPOLY: "monopoly",
    ActionType.PLAY_YEAR_OF_PLENTY: "year_of_plenty",
    ActionType.PLAY_ROAD_BUILDING: "road_building",
    ActionType.MOVE_ROBBER: "robber",
    ActionType.MARITIME_TRADE: "bank_trade",
    ActionType.DISCARD: "discard",
}
"""Engine actions that get an event row, by the event kind they become."""


class TimelineWatcher:
    """Evaluate every seat around each event and at each turn start.

    Attributes:
        policy: The network whose value head is asked.
        game: The current game's identifier.
        events: Event rows of the current game.
        snapshots: Snapshot rows of the current game.
    """

    def __init__(self, policy: ActorCritic) -> None:
        """Hold the evaluating network.

        Args:
            policy: Any trained policy; switched to evaluation mode.
        """
        self.policy = policy.eval()
        self.game = -1
        self.events: list[dict[str, Any]] = []
        self.snapshots: list[dict[str, Any]] = []
        self._turn = -1
        self._last: tuple[np.ndarray, np.ndarray] | None = None
        self._produced: dict[Color, np.ndarray] = {}
        self._dev_hand: dict[Color, np.ndarray] = {}
        self._holders = (-1, -1)

    # ---------- GameWatcher interface ----------

    def start(self, env: CatanAECEnv, game_id: int) -> None:
        """Reset for a new game.

        Args:
            env: The environment, just reset.
            game_id: The game's identifier.
        """
        state = env.game.state
        self.game = game_id
        self.events, self.snapshots = [], []
        self._turn = -1
        self._produced = {c: np.zeros(len(RESOURCES), dtype=int) for c in state.colors}
        self._dev_hand = {c: dev_hand(state, c) for c in state.colors}
        self._holders = holders(state)
        self._last = self._evaluate(env)

    def after_step(self, env: CatanAECEnv, step: StepResult) -> None:
        """Record an event row for a meaningful step, and a snapshot at a new turn.

        Args:
            env: The environment, after the step.
            step: What the step did.
        """
        state = env.game.state
        if step.action is not None and step.action.action_type is ActionType.ROLL:
            for color, delta in step.deltas.items():
                self._produced[color] += np.maximum(delta, 0)
        kind = self._kind(step)
        if kind is not None:
            after = self._evaluate(env)
            self.events.append(self._event_row(env, step, kind, after))
            self._last = after
        self._holders = holders(state)
        self._dev_hand = {c: dev_hand(state, c) for c in state.colors}
        over = env.game.winning_color() is not None
        if state.num_turns != self._turn and not state.is_initial_build_phase:
            self._turn = state.num_turns
            if not over:
                self._snapshot(env)

    def finish(self, env: CatanAECEnv) -> dict[str, list[dict[str, Any]]]:
        """Hand over the game's tables.

        Args:
            env: The environment at the end of the game.

        Returns:
            `events` and `snapshots` rows.
        """
        return {"events": self.events, "snapshots": self.snapshots}

    # ---------- evaluation ----------

    def _evaluate(self, env: CatanAECEnv) -> tuple[np.ndarray, np.ndarray]:
        """Ask the value head about every seat, and read every seat's VP.

        Args:
            env: The environment.

        Returns:
            Values and actual victory points, both indexed by seat.
        """
        agents = seat_agents(env)
        batch = np.stack([env.observe(a)["observation"] for a in agents])
        return self._values(batch), np.array(
            [actual_vp(env.game.state, env.color_of(a)) for a in agents]
        )

    def _values(self, batch: np.ndarray) -> np.ndarray:
        """Run the value head on a batch of observations.

        Args:
            batch: Encoded observations, one per row.

        Returns:
            One value per row.
        """
        with torch.no_grad():
            _, values = self.policy(torch.from_numpy(batch))
        return values.numpy().astype(np.float64)

    def _shadow_prices(self, env: CatanAECEnv, agent: str) -> np.ndarray:
        """Change in one seat's value from one more card of each resource.

        The card is added to the hand in the game state, the observation is
        re-encoded, and the card is taken away again.

        Args:
            env: The environment.
            agent: The seat to probe.

        Returns:
            Value with one more card minus value now, in `RESOURCES` order.
        """
        state = env.game.state
        key = player_key(state, env.color_of(agent))
        batch = [env.observe(agent)["observation"]]
        for resource in RESOURCES:
            state.player_state[f"{key}_{resource}_IN_HAND"] += 1
            batch.append(env.observe(agent)["observation"])
            state.player_state[f"{key}_{resource}_IN_HAND"] -= 1
        values = self._values(np.stack(batch))
        return values[1:] - values[0]

    # ---------- rows ----------

    def _kind(self, step: StepResult) -> str | None:
        """Name a step's event kind, or `None` for a minor step.

        Args:
            step: What the step did.

        Returns:
            The kind, `"player_trade"` for a completed trade, or `None`.
        """
        if step.action is None:
            return "player_trade" if step.trade is not None else None
        return MAJOR.get(step.action.action_type)

    def _event_row(
        self,
        env: CatanAECEnv,
        step: StepResult,
        kind: str,
        after: tuple[np.ndarray, np.ndarray],
    ) -> dict[str, Any]:
        """Describe one event and the values around it.

        Args:
            env: The environment, after the event.
            step: What the step did.
            kind: The event kind.
            after: Values and VP by seat after the event.

        Returns:
            The row.
        """
        state = env.game.state
        seat_of = {color: i for i, color in enumerate(state.colors)}
        actor = step.trade.proposer if kind == "player_trade" else step.action.color
        before_values, before_vp = self._last
        row: dict[str, Any] = {
            "game": self.game,
            "seq": len(self.events),
            "turn": step.turn,
            "seat": seat_of[actor],
            "kind": kind,
            "initial": step.initial,
            "free": step.free_road and kind == "road",
            **self._details(env, step, kind, actor, seat_of),
            "road_before": self._holders[0],
            "army_before": self._holders[1],
            "road_after": holders(state)[0],
            "army_after": holders(state)[1],
        }
        for seat in range(len(state.colors)):
            row[f"value_before_{seat}"] = float(before_values[seat])
            row[f"value_after_{seat}"] = float(after[0][seat])
            row[f"vp_before_{seat}"] = int(before_vp[seat])
            row[f"vp_after_{seat}"] = int(after[1][seat])
        return row

    def _details(
        self,
        env: CatanAECEnv,
        step: StepResult,
        kind: str,
        actor: Color,
        seat_of: dict[Color, int],
    ) -> dict[str, Any]:
        """The kind-specific facts of an event.

        Args:
            env: The environment, after the event.
            step: What the step did.
            kind: The event kind.
            actor: The colour that acted.
            seat_of: Play-order position by colour.

        Returns:
            `dice`, `node`, `edge`, `tile`, `pips`, `resource`,
            `other_seat`, `give` and `get`, with -1 or `""` where they do
            not apply.
        """
        details: dict[str, Any] = {
            "dice": -1,
            "node": -1,
            "edge": "",
            "tile": "",
            "pips": -1,
            "resource": "",
            "other_seat": -1,
            "give": "",
            "get": "",
        }
        value = step.action.value if step.action is not None else None
        catan_map = env.game.state.board.map
        if kind == "roll":
            details["dice"] = sum(value)
        elif kind in ("settlement", "city"):
            details["node"] = value
            details["pips"] = sum(node_pips(catan_map, value).values())
        elif kind == "road":
            details["edge"] = f"{min(value)}-{max(value)}"
        elif kind == "buy_dev":
            drawn = dev_hand(env.game.state, actor) - self._dev_hand[actor]
            details["resource"] = (
                DEV_CARDS[int(np.argmax(drawn))] if drawn.any() else ""
            )
        elif kind == "monopoly":
            details["resource"] = value or ""
        elif kind == "robber":
            coordinate, victim, stolen = value
            details["tile"] = ",".join(map(str, coordinate))
            details["other_seat"] = seat_of[victim] if victim else -1
            details["resource"] = stolen or ""
        elif kind in ("bank_trade", "year_of_plenty", "discard"):
            delta = step.deltas[actor]
            details["give"] = _cards(-np.minimum(delta, 0))
            details["get"] = _cards(np.maximum(delta, 0))
        elif kind == "player_trade":
            details["other_seat"] = seat_of[step.trade.partner]
            details["give"] = "+".join(step.trade.offer.give)
            details["get"] = "+".join(step.trade.offer.want)
        return details

    def _snapshot(self, env: CatanAECEnv) -> None:
        """Record every seat's position and value at the start of a turn.

        The values become the "before" values of the turn's first event.

        Args:
            env: The environment at the start of a turn.
        """
        state = env.game.state
        values, vps = self._evaluate(env)
        self._last = (values, vps)
        agents = seat_agents(env)
        current = state.colors.index(state.current_color())
        shadow = self._shadow_prices(env, agents[current])
        for seat, agent in enumerate(agents):
            color = env.color_of(agent)
            key = player_key(state, color)
            ps = state.player_state
            buildings = state.buildings_by_color[color]
            row = {
                "game": self.game,
                "turn": state.num_turns,
                "seat": seat,
                "current": seat == current,
                "value": float(values[seat]),
                "vp": int(vps[seat]),
                "visible_vp": ps[f"{key}_VICTORY_POINTS"],
                "hand": sum(ps[f"{key}_{r}_IN_HAND"] for r in RESOURCES),
                "settlements": len(buildings.get("SETTLEMENT", [])),
                "cities": len(buildings.get("CITY", [])),
                "roads": len(buildings.get("ROAD", [])),
                "road_length": ps[f"{key}_LONGEST_ROAD_LENGTH"],
                "knights": ps[f"{key}_PLAYED_KNIGHT"],
                "dev_hand": int(dev_hand(state, color).sum()),
                "has_road": bool(ps[f"{key}_HAS_ROAD"]),
                "has_army": bool(ps[f"{key}_HAS_ARMY"]),
            }
            for i, resource in enumerate(RESOURCES):
                row[f"produced_{resource}"] = int(self._produced[color][i])
                row[f"shadow_{resource}"] = (
                    float(shadow[i]) if seat == current else None
                )
            self.snapshots.append(row)


def seat_agents(env: CatanAECEnv) -> list[str]:
    """List agent names in play order.

    Args:
        env: The environment.

    Returns:
        The agent playing each seat, seat 0 first.
    """
    by_color = {env.color_of(a): a for a in env.possible_agents}
    return [by_color[color] for color in env.game.state.colors]


def actual_vp(state: Any, color: Color) -> int:
    """A seat's victory points, including hidden VP cards.

    Args:
        state: Catanatron's game state.
        color: The seat.

    Returns:
        The points.
    """
    return state.player_state[f"{player_key(state, color)}_ACTUAL_VICTORY_POINTS"]


def dev_hand(state: Any, color: Color) -> np.ndarray:
    """A seat's unplayed development cards by type.

    Args:
        state: Catanatron's game state.
        color: The seat.

    Returns:
        Counts in `DEV_CARDS` order.
    """
    key = player_key(state, color)
    return np.array([state.player_state[f"{key}_{card}_IN_HAND"] for card in DEV_CARDS])


def holders(state: Any) -> tuple[int, int]:
    """Who holds Longest Road and Largest Army.

    Args:
        state: Catanatron's game state.

    Returns:
        The seats holding each, or -1.
    """
    road = army = -1
    for seat, color in enumerate(state.colors):
        key = player_key(state, color)
        if state.player_state[f"{key}_HAS_ROAD"]:
            road = seat
        if state.player_state[f"{key}_HAS_ARMY"]:
            army = seat
    return road, army


def _cards(counts: np.ndarray) -> str:
    """Write resource counts as a `+`-joined listdeck.

    Args:
        counts: Non-negative counts in `RESOURCES` order.

    Returns:
        Such as `"WHEAT+WHEAT+ORE"`.
    """
    return "+".join(r for r, n in zip(RESOURCES, counts) for _ in range(int(n)))
