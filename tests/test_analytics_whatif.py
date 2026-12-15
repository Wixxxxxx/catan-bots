"""Tests for what-if playouts: exact replays, branching, and their summary."""

import copy
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from catan_bots.analytics.simulation import SimulationConfig, load_table, simulate
from catan_bots.analytics.whatif import (
    _check,
    describe,
    locate,
    paired,
    playout,
    replay_to,
    select_positions,
    summarize,
)
from catan_bots.envs import CatanAECEnv
from catan_bots.training import workers
from catan_bots.training.agents import PolicyAgent
from catan_bots.training.architectures import build_policy, policy_from_snapshot
from catan_bots.training.config import TrainingConfig
from catan_bots.training.league import load_snapshot

TURNS = 60


@pytest.fixture(name="policy_file", scope="module")
def fixture_policy_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small untrained MLP saved as a policy file."""
    config = TrainingConfig(hidden_sizes=(16,), num_workers=1)
    policy = build_policy(config, workers.make_env(config))
    path = tmp_path_factory.mktemp("policy") / "tiny.pt"
    torch.save(policy.snapshot(), path)
    return path


@pytest.fixture(name="recorded", scope="module")
def fixture_recorded(
    tmp_path_factory: pytest.TempPathFactory, policy_file: Path
) -> Path:
    """One short game of the tiny policy in every seat, with its timeline."""
    output = tmp_path_factory.mktemp("sim")
    config = SimulationConfig(
        seats=(str(policy_file),),
        games=1,
        workers=1,
        turn_limit=TURNS,
        evaluator=str(policy_file),
    )
    simulate(config, output)
    return output


def test_replays_reach_every_recorded_decision(
    recorded: Path, policy_file: Path
) -> None:
    """Replaying from the seed reaches each event's decision and repeats its move."""
    policy = policy_from_snapshot(load_snapshot(policy_file))
    env = CatanAECEnv(turn_limit=TURNS)
    events = load_table(recorded, "events").sort("seq").to_dicts()
    steps = locate(policy, env, 0, 0)
    assert len(steps) == len(events)
    for event in events[:: max(1, len(events) // 12)]:
        agent = replay_to(policy, env, 0, steps[event["seq"]])
        seat = env.game.state.colors.index(env.color_of(agent))
        actual = PolicyAgent(policy).act(env, agent, env.observe(agent))
        _check(env, actual, seat, event)


def test_reseeded_copies_share_or_split_their_future(policy_file: Path) -> None:
    """The same seed replays the same playout; other seeds change it."""
    policy = policy_from_snapshot(load_snapshot(policy_file))
    env = CatanAECEnv(turn_limit=TURNS)
    replay_to(policy, env, 3, 40)
    action = int(np.flatnonzero(env.observe(env.agent_selection)["action_mask"])[0])
    first = copy.deepcopy(env)
    second = copy.deepcopy(env)
    first.reseed(11)
    second.reseed(11)
    assert first._random.state == second._random.state
    assert (
        first.game.state.development_listdeck == second.game.state.development_listdeck
    )
    second.reseed(12)
    assert first._random.state != second._random.state
    assert playout(policy, env, action, 5) == playout(policy, env, action, 5)


def replay_dict(kinds: list[str], decisive: int, winner: int = 0) -> dict:
    """A small replay in the shape `DynamicsBuilder.replays` gives."""
    events = [
        {
            "seq": i,
            "kind": k,
            "seat": (i // 2) % 4,
            "moved": 0.01 * i,
            "initial": i < 8,
            "turn": i,
        }
        for i, k in enumerate(kinds)
    ]
    return {"events": events, "decisive": decisive, "winner": winner}


def test_positions_skip_the_final_move() -> None:
    """Openings once per seat, the biggest choice swings, and never the last move."""
    kinds = ["settlement", "road"] * 4 + ["roll", "city", "robber", "roll", "city"]
    chosen = dict(select_positions(replay_dict(kinds, decisive=12), swings=2))
    assert [s for s, r in chosen.items() if r == "opening"] == [0, 2, 4, 6]
    assert 12 not in chosen
    assert chosen.get(10) == "swing" or chosen.get(10) == "decisive"
    assert chosen.get(8) is None


def test_paired_difference_and_error() -> None:
    """Paired results give the mean difference and its standard error."""
    mean, se = paired([1, 1, 0, 1], [0, 1, 0, 0])
    assert mean == pytest.approx(0.5)
    assert se == pytest.approx(np.std([1, 0, 0, 1], ddof=1) / 2)


def test_summary_flags_clearly_better_moves() -> None:
    """A candidate two standard errors ahead of the move played is flagged."""
    rng = np.random.default_rng(0)
    base = (rng.random(400) < 0.3).astype(int).tolist()
    better = [1 if b or rng.random() < 0.3 else 0 for b in base]
    rows = []
    for action, outcomes, actual in ((1, base, True), (2, better, False)):
        rows.append(
            {
                "game": 7,
                "seed": 7,
                "seq": 30,
                "step": 99,
                "turn": 40,
                "seat": 2,
                "reason": "swing",
                "action": action,
                "label": f"move {action}",
                "kind": "BUILD_CITY",
                "node": 3,
                "edge": "",
                "tile": "",
                "prior": 0.6 if actual else 0.2,
                "actual": actual,
                "outcomes": outcomes,
                "truncated": 0,
            }
        )
    by_game, summary = summarize(pl.DataFrame(rows))
    position = by_game[7][0]
    assert position["clearly_better"] and not position["actual_best"]
    assert position["candidates"][0]["label"] == "move 2"
    assert summary["positions"] == 1 and summary["clearly_better"] == 1.0
    assert summary["missed"][0]["best"] == "move 2"


def test_moves_are_described_in_words() -> None:
    """Action-table entries read as moves."""
    env = CatanAECEnv()
    env.reset(seed=0)
    table = env.table
    settle = next(
        i
        for i, k in enumerate(table.keys)
        if getattr(k[0], "name", "") == "BUILD_SETTLEMENT"
    )
    end = next(
        i for i, k in enumerate(table.keys) if getattr(k[0], "name", "") == "END_TURN"
    )
    assert "pips" in describe(env, settle, 0)["label"]
    assert describe(env, end, 0)["label"] == "End turn"
