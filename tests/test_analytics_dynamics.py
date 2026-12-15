"""Tests for timeline recording and the win-probability dynamics built on it."""

import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from catan_bots.analytics import simulation
from catan_bots.analytics.dynamics import (
    DynamicsBuilder,
    WinCalibration,
    _compact,
    _logistic,
    dynamics_takeaways,
    isotonic,
    stage_label,
)
from catan_bots.analytics.insights import InsightBuilder
from catan_bots.analytics.recorder import GameRecorder
from catan_bots.analytics.simulation import SimulationConfig, load_table, simulate
from catan_bots.analytics.timeline import MAJOR, TimelineWatcher
from catan_bots.envs import CatanAECEnv
from catan_bots.training import workers
from catan_bots.training.agents import make_baseline
from catan_bots.training.architectures import build_policy, policy_from_snapshot
from catan_bots.training.config import TrainingConfig
from catan_bots.training.league import load_snapshot

BOT = "greedy_settler"


@pytest.fixture(name="evaluator", scope="module")
def fixture_evaluator(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small untrained MLP saved as a policy file."""
    config = TrainingConfig(hidden_sizes=(16,), num_workers=1)
    policy = build_policy(config, workers.make_env(config))
    path = tmp_path_factory.mktemp("policy") / "tiny.pt"
    torch.save(policy.snapshot(), path)
    return path


@pytest.fixture(name="timeline_sim", scope="module")
def fixture_timeline_sim(
    tmp_path_factory: pytest.TempPathFactory, evaluator: Path
) -> Path:
    """Simulate 16 baseline games scored by the tiny network."""
    output = tmp_path_factory.mktemp("timeline")
    config = SimulationConfig(
        seats=(BOT,),
        games=16,
        workers=2,
        chunk_size=8,
        turn_limit=400,
        evaluator=str(evaluator),
    )
    simulate(config, output)
    return output


def test_events_cover_every_major_action(evaluator: Path) -> None:
    """One event per meaningful engine action and completed trade, with values."""
    env = CatanAECEnv(turn_limit=300)
    watcher = TimelineWatcher(policy_from_snapshot(load_snapshot(evaluator)))
    agents = {a: make_baseline("greedy_trader") for a in env.possible_agents}
    record = GameRecorder(env, (watcher,)).play(
        agents, dict.fromkeys(env.possible_agents, BOT), seed=4, game_id=4
    )
    actions = [a for a in env.game.state.actions if a.action_type in MAJOR]
    events = record.extra["events"]
    assert len(events) == len(actions) + len(record.trades)
    assert [e["seq"] for e in events] == list(range(len(events)))
    for e in events:
        assert all(math.isfinite(e[f"value_after_{s}"]) for s in range(4))
    winner = record.game["winner_seat"]
    if winner >= 0:
        assert events[-1][f"vp_after_{winner}"] >= 10


def test_snapshots_have_one_current_player_per_turn(timeline_sim: Path) -> None:
    """Four rows per turn, exactly one current, shadow prices only for it."""
    snaps = load_table(timeline_sim, "snapshots")
    per_turn = snaps.group_by("game", "turn").agg(
        pl.len().alias("rows"), pl.col("current").sum().alias("current")
    )
    assert (per_turn["rows"] == 4).all() and (per_turn["current"] == 1).all()
    assert snaps.filter(pl.col("current"))["shadow_ORE"].null_count() == 0
    assert snaps.filter(~pl.col("current"))["shadow_ORE"].null_count() == (
        snaps.filter(~pl.col("current")).height
    )


def test_isotonic_is_monotone_and_keeps_the_mean() -> None:
    """The fitted rates never fall and average to the outcome rate."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    y = (rng.random(5000) < 1 / (1 + np.exp(-2 * x))).astype(float)
    centres, rates = isotonic(x, y, 30)
    assert np.all(np.diff(rates) >= -1e-12)
    assert np.all(np.diff(centres) > 0)
    assert np.interp(x, centres, rates).mean() == pytest.approx(y.mean(), abs=0.02)


def test_logistic_recovers_known_coefficients() -> None:
    """Newton's method finds the coefficients that generated the data."""
    rng = np.random.default_rng(1)
    features = rng.normal(size=(20_000, 2))
    logits = 0.3 + features @ np.array([1.5, -0.7])
    outcome = (rng.random(20_000) < 1 / (1 + np.exp(-logits))).astype(float)
    assert _logistic(features, outcome) == pytest.approx([1.5, -0.7], abs=0.08)


def test_calibrated_probabilities_sum_to_about_one(timeline_sim: Path) -> None:
    """At each evaluation point the four seats' probabilities share one whole."""
    games = load_table(timeline_sim, "games").filter(~pl.col("truncated"))
    players = load_table(timeline_sim, "players").join(games.select("game"), on="game")
    snaps = load_table(timeline_sim, "snapshots").join(games.select("game"), on="game")
    calibration = WinCalibration(snaps, players.select("game", "seat", "won"))
    x = (snaps["value"] + snaps["vp"] / 10).to_numpy()
    keys = (snaps["game"] * 10_000 + snaps["turn"]).to_numpy()
    p = calibration.probabilities(x, keys)
    sums = pl.DataFrame({"k": keys, "p": p}).group_by("k").agg(pl.col("p").sum())
    assert sums["p"].mean() == pytest.approx(1.0, abs=0.15)
    assert ((p >= 0) & (p <= 1)).all()


def test_dynamics_sections_and_replays(timeline_sim: Path) -> None:
    """Every section builds, and replays end with the winner at 100%."""
    tables = {
        t: load_table(timeline_sim, t)
        for t in ("games", "players", "events", "snapshots")
    }
    games = tables["games"].filter(~pl.col("truncated"))
    sample = games["game"].to_list()[:3]
    builder = DynamicsBuilder(
        tables["games"], tables["players"], tables["events"], tables["snapshots"]
    )
    d = builder.build(sample)
    assert set(d) >= {"calibration", "impact", "turning_points", "resource_values"}
    assert set(d) >= {"pivots", "comebacks", "next_moves", "replays"}
    for replay in d["replays"]:
        last = replay["events"][-1]
        assert last["p"][replay["winner"]] == 1.0
        assert 0 <= replay["decisive"] < len(replay["events"])
        assert len(replay["curve"]) == len(replay["turns"])
    for finding in dynamics_takeaways(d):
        assert {"view", "headline", "detail"} <= set(finding)


def test_dataset_includes_dynamics_when_recorded(timeline_sim: Path) -> None:
    """The dashboard dataset gets dynamics and insights from a timeline run."""
    insights = InsightBuilder.from_directory(timeline_sim).build(title="t")
    assert "dynamics" in insights and "insights" in insights
    replays = {r["game"] for r in insights["dynamics"]["replays"]}
    samples = {g["game"] for g in insights["samples"]["games"]}
    assert replays == samples


@pytest.mark.parametrize(("turn", "label"), [(0, "0-19"), (39, "20-39"), (80, "80+")])
def test_stage_labels(turn: int, label: str) -> None:
    """Turns fall in the expected stage."""
    assert stage_label(turn) == label


def test_compact_keeps_seat_and_node_zero() -> None:
    """Zero is a real seat or node, not a missing value."""
    event = {
        "seq": 3,
        "turn": 1,
        "seat": 1,
        "kind": "player_trade",
        "p": [],
        "delta": 0.0,
        "moved": 0.0,
        "vp": [],
        "other": 0,
        "node": 0,
        "road": -1,
        "edge": "",
        "initial": False,
    }
    compact = _compact(event)
    assert compact["other"] == 0 and compact["node"] == 0
    assert "road" not in compact and "edge" not in compact and "initial" not in compact


def test_a_workers_first_game_replays_like_any_other(evaluator: Path) -> None:
    """Loading the policy must not shift the first game's random draws."""
    config = SimulationConfig(seats=(str(evaluator),), games=1, turn_limit=40)
    simulation._init_worker(asdict(config))
    _, (fresh,) = simulation._play_chunk(simulation.Chunk(0, 0, 1))
    _, (cached,) = simulation._play_chunk(simulation.Chunk(0, 0, 1))
    assert fresh.game == cached.game
    assert fresh.players == cached.players
