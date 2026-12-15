"""Tests for recording games, simulating them in parallel and summarising them."""

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from catanatron.models.map import CatanMap

from catan_bots.analytics.__main__ import main
from catan_bots.analytics.insights import (
    InsightBuilder,
    board_geometry,
    group_win_rates,
    takeaways,
    write_dataset,
)
from catan_bots.analytics.recorder import (
    BUILD_KINDS,
    RESOURCES,
    GameRecorder,
    describe_board,
    hands,
)
from catan_bots.analytics.simulation import SimulationConfig, load_table, simulate
from catan_bots.envs import CatanAECEnv
from catan_bots.training.agents import make_baseline

COSTS = {
    "road": {"WOOD": 1, "BRICK": 1},
    "settlement": {"WOOD": 1, "BRICK": 1, "SHEEP": 1, "WHEAT": 1},
    "city": {"WHEAT": 2, "ORE": 3},
    "dev_card": {"SHEEP": 1, "WHEAT": 1, "ORE": 1},
}
GAINS = ("produced", "starting", "bank_got", "player_got", "stolen")
GAINS += ("monopoly_got", "plenty_got")
LOSSES = ("bank_given", "player_given", "robbed", "discarded", "monopoly_lost")
BOT = "greedy_settler"


def play(env: CatanAECEnv, seed: int, bot: str = BOT):
    """Record one game with the same baseline bot in every seat."""
    agents = {agent: make_baseline(bot) for agent in env.possible_agents}
    labels = dict.fromkeys(env.possible_agents, bot)
    return GameRecorder(env).play(agents, labels, seed=seed, game_id=seed)


@pytest.mark.parametrize("bot", ["greedy_settler", "greedy_trader"])
def test_every_card_is_accounted_for(bot: str) -> None:
    """Each hand at the end equals its recorded gains minus losses and spending."""
    env = CatanAECEnv(turn_limit=300)
    for seed in range(4):
        record = play(env, seed, bot)
        final = hands(env.game.state)
        for row, color in zip(record.players, env.game.state.colors):
            for index, resource in enumerate(RESOURCES):
                gained = sum(row[f"{flow}_{resource}"] for flow in GAINS)
                lost = sum(row[f"{flow}_{resource}"] for flow in LOSSES)
                spent = sum(
                    row[f"built_{kind}"] * cost.get(resource, 0)
                    for kind, cost in COSTS.items()
                )
                assert gained - lost - spent == final[color][index], (seed, resource)


def test_game_row_matches_the_game() -> None:
    """Winner, rolls and openings agree with catanatron's own state."""
    env = CatanAECEnv(turn_limit=300)
    record = play(env, 3)
    state = env.game.state
    rolls = [a for a in state.actions if a.action_type.name == "ROLL"]
    assert sum(record.game[f"rolled_{t}"] for t in range(2, 13)) == len(rolls)
    winner = env.game.winning_color()
    if winner is None:  # the baseline bots are not seeded, so a game may time out
        assert record.game["winner_seat"] == -1 and record.game["truncated"]
        assert not any(row["won"] for row in record.players)
    else:
        assert record.game["winner_seat"] == state.colors.index(winner)
        assert sum(row["won"] for row in record.players) == 1
    for row in record.players:
        assert row["opening_1"] >= 0 and row["opening_2"] >= 0
        assert row["opening_pips"] == row["opening_1_pips"] + row["opening_2_pips"]
        assert set(BUILD_KINDS) <= {k.removeprefix("built_") for k in row}


def test_trade_rows_match_player_trade_flows() -> None:
    """Completed trade rows and the per-player trade flows tell the same story."""
    env = CatanAECEnv(turn_limit=300)
    record = play(env, 1, "greedy_trader")
    given = sum(
        len(row["give"].split("+")) + len(row["want"].split("+"))
        for row in record.trades
    )
    moved = sum(row[f"player_given_{r}"] for row in record.players for r in RESOURCES)
    assert given == moved


def test_board_has_nine_ports_on_neighbouring_nodes() -> None:
    """Four 3:1 ports and five 2:1 ports, each on two adjacent coastal nodes."""
    env = CatanAECEnv()
    env.reset(seed=5)
    catan_map: CatanMap = env.game.state.board.map
    board = describe_board(catan_map, env.game.state.board.robber_coordinate)
    kinds = [port["resource"] for port in board["ports"]]
    assert kinds.count("ANY") == 4 and sorted(set(kinds) - {"ANY"}) == sorted(RESOURCES)
    geometry = board_geometry()
    for port in board["ports"]:
        a, b = (geometry["nodes"][str(n)] for n in port["nodes"])
        assert math.dist(a, b) == pytest.approx(1.0, abs=1e-3)
    assert sum(board["pips"].values()) == 58


def test_geometry_places_shared_corners_once() -> None:
    """A node shared by several tiles sits at the same point from each tile."""
    geometry = board_geometry()
    env = CatanAECEnv()
    env.reset(seed=0)
    angles = {"NORTH": -90, "NORTHEAST": -30, "SOUTHEAST": 30}
    angles |= {"SOUTH": 90, "SOUTHWEST": 150, "NORTHWEST": 210}
    for (x, y, z), tile in env.game.state.board.map.land_tiles.items():
        cx, cy = geometry["tiles"][f"{x},{y},{z}"]
        for ref, node in tile.nodes.items():
            angle = math.radians(angles[ref.value])
            expected = (cx + math.cos(angle), cy + math.sin(angle))
            assert geometry["nodes"][str(node)] == pytest.approx(expected, abs=1e-3)


@pytest.fixture(name="simulation", scope="module")
def fixture_simulation(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Simulate 12 baseline games in two worker processes."""
    output = tmp_path_factory.mktemp("sim")
    config = SimulationConfig(
        seats=(BOT,), games=12, workers=2, chunk_size=4, turn_limit=400
    )
    assert simulate(config, output) == 12
    return output


def test_simulation_writes_every_table(simulation: Path) -> None:
    """Games, players, trades and bank trades are all written and consistent."""
    games = load_table(simulation, "games")
    players = load_table(simulation, "players")
    assert sorted(games["game"].to_list()) == list(range(12))
    assert players.height == 4 * 12
    assert players.group_by("game").len()["len"].to_list() == [4] * 12
    assert len(list((simulation / "games").glob("*.parquet"))) == 3


def test_simulation_rotates_seats_and_skips_finished_chunks(simulation: Path) -> None:
    """Rerunning does nothing; other settings in the same directory are refused."""
    config = SimulationConfig(
        seats=(BOT,), games=12, workers=2, chunk_size=4, turn_limit=400
    )
    assert simulate(config, simulation) == 0
    with pytest.raises(ValueError, match="seed"):
        simulate(
            SimulationConfig(
                seats=(BOT,), games=12, chunk_size=4, seed=9, turn_limit=400
            ),
            simulation,
        )


def test_seat_specs_expand_or_fail() -> None:
    """One spec fills every seat; four specs are kept; other counts fail."""
    assert SimulationConfig(seats=("a",), games=1).seat_specs(4) == ("a",) * 4
    assert SimulationConfig(seats=tuple("abcd"), games=1).seat_specs(4) == tuple("abcd")
    with pytest.raises(ValueError):
        SimulationConfig(seats=("a", "b"), games=1).seat_specs(4)


def test_insights_cover_every_section(simulation: Path) -> None:
    """Every section is built and the win rates add up."""
    insights = InsightBuilder.from_directory(simulation).build(title="test")
    expected = {"meta", "takeaways", "overview", "openings", "board"}
    expected |= {"resources", "dice", "trades", "timeline", "samples", "map"}
    assert set(insights) == expected
    meta = insights["meta"]
    assert meta["games"] == 12
    seats = insights["overview"]["seats"]
    assert sum(s["n"] for s in seats) == 4 * meta["decided"]
    assert sum(s["rate"] * s["n"] for s in seats) == pytest.approx(meta["decided"])
    pips = insights["openings"]["pips"]
    assert sum(g["n"] for g in pips) == 4 * meta["decided"]
    rolls = insights["dice"]["rolls"]
    assert sum(r["share"] for r in rolls) == pytest.approx(1.0)
    assert len(insights["samples"]["games"]) == meta["decided"]
    json.dumps(insights)


def test_bins_keep_their_order() -> None:
    """Binned groups come back in bin order, not text order."""
    from catan_bots.analytics.insights import TRADE_BINS, bin_labels, binned

    players = pl.DataFrame({"player_trades": [0, 1, 4, 7, 12], "won": [True] * 5})
    groups = group_win_rates(
        players, binned("player_trades", TRADE_BINS), bin_labels(TRADE_BINS)
    )
    assert [g["group"] for g in groups] == ["0", "1-2", "3-5", "6-9", "10+"]


def test_takeaways_skip_small_groups() -> None:
    """A comparison needs groups of at least 200 players to be quoted."""
    small = [{"group": "a", "rate": 0.5, "n": 10}, {"group": "b", "rate": 0.1, "n": 10}]
    large = [
        {"group": "a", "rate": 0.4, "n": 500},
        {"group": "b", "rate": 0.2, "n": 500},
    ]
    base = {
        "openings": {"pips": small, "diversity": small, "six_eight": []},
        "overview": {"seats": [], "vp_sources": []},
        "resources": {"production_rank": []},
        "timeline": {"dev_cards": []},
        "trades": {"by_count": small},
    }
    assert takeaways(base) == []
    base["openings"]["pips"] = large
    found = takeaways(base)
    assert [f["headline"] for f in found] == ["Open on a pips"]
    assert "40%" in found[0]["detail"] and "20%" in found[0]["detail"]


def test_write_dataset_lists_each_name_once(tmp_path: Path) -> None:
    """Rewriting a dataset replaces its index entry."""
    insights = {"meta": {"title": "T", "games": 3, "generated": "2026-01-01"}}
    write_dataset(tmp_path, "one", insights)
    write_dataset(tmp_path, "one", {"meta": {**insights["meta"], "games": 5}})
    write_dataset(tmp_path, "two", insights)
    index = json.loads((tmp_path / "datasets.json").read_text())
    assert [(e["name"], e["games"]) for e in index] == [("one", 5), ("two", 3)]


def test_insights_command_writes_the_dataset(simulation: Path, tmp_path: Path) -> None:
    """The command line summarises a simulation into the dashboard folder."""
    assert (
        main(
            [
                "insights",
                str(simulation),
                "--name",
                "bots",
                "--dashboard",
                str(tmp_path),
            ]
        )
        == 0
    )
    data = json.loads((tmp_path / "data" / "bots.json").read_text())
    assert data["meta"]["title"] == "bots"
    assert np.isfinite(data["meta"]["mean_turns"])


def test_robber_moves_match_sevens_and_knights() -> None:
    """Every seven and every knight moves the robber exactly once.

    The exception: a knight that completes Largest Army can win the game on
    the spot, which then ends before the robber moves.
    """
    env = CatanAECEnv(turn_limit=300)
    for seed in range(12):
        record = play(env, seed)
        knights = sum(row["played_KNIGHT"] for row in record.players)
        last = env.game.state.actions[-1].action_type.name
        won_by_knight = int(last == "PLAY_KNIGHT_CARD")
        causes = [move["cause"] for move in record.robber_moves]
        assert causes.count("seven") == record.game["rolled_7"]
        assert causes.count("knight") == knights - won_by_knight
    tiles = {",".join(map(str, c)) for c in env.game.state.board.map.land_tiles}
    assert {move["tile"] for move in record.robber_moves} <= tiles


def test_map_counts_cover_every_board(simulation: Path) -> None:
    """Spots, tiles and openings are counted once per decided game."""
    insights = InsightBuilder.from_directory(simulation).build(title="test")
    board = insights["map"]
    decided = insights["meta"]["decided"]
    assert len(board["topology"]) == 54
    assert sum(s["available"] for s in board["spot_pips"]) == 54 * decided
    assert sum(s["picked"] for s in board["spot_pips"]) == 8 * decided
    assert sum(k["available"] for k in board["tile_kinds"].values()) == 19 * decided
    assert board["tile_kinds"]["DESERT"]["available"] == decided
    assert sum(n["available"] for n in board["numbers"].values()) == 18 * decided
    games = load_table(simulation, "games").filter(~pl.col("truncated"))
    robber = load_table(simulation, "robber_moves").join(games, on="game")
    assert board["robber"]["moves"] == robber.height > 0
    shares = sum(k["robber_share"] for k in board["tile_kinds"].values())
    assert shares == pytest.approx(1.0)
