"""Board-level statistics for the interactive map: tiles, numbers, spots, ports, robber.

Resources and numbers are shuffled every game, so a position on the map means
nothing across games. These statistics are therefore grouped by *kind*: a
tile kind is a resource and number (such as ore on 8), a spot kind is the
number of pips around an intersection or the resources it touches. The
dashboard draws one real board and, when a piece of it is clicked, looks up
that piece's kind here.

Definitions used throughout:

- A player *touches* a tile kind when either opening settlement sits on a
  corner of a tile of that kind.
- A tile is *settled* when any player's opening settlement sits on one of its
  corners. The settle rate is settled tiles over tiles on the boards.
- A spot's *pick rate* is opening settlements placed on spots of a kind over
  the number of such spots on the boards (54 per board, before the distance
  rule removes any).
"""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

import polars as pl

from catan_bots.analytics.recorder import PIPS, RESOURCES
from catan_bots.envs import CatanAECEnv
from catan_bots.training.evaluator import wilson_interval

Coordinate = str
"""A tile coordinate as `"x,y,z"`, the key used in board descriptions."""


def node_tiles() -> dict[int, list[Coordinate]]:
    """List the land tiles around every intersection of the base board.

    Returns:
        Node id to the coordinates of its adjacent land tiles (one to three).
    """
    env = CatanAECEnv()
    env.reset(seed=0)
    catan_map = env.game.state.board.map
    coordinate = {id(tile): coord for coord, tile in catan_map.land_tiles.items()}
    return {
        node: [",".join(map(str, coordinate[id(tile)])) for tile in tiles]
        for node, tiles in catan_map.adjacent_tiles.items()
    }


def rate(hits: int, total: int) -> dict[str, float]:
    """A proportion with its 95% Wilson interval.

    Args:
        hits: Successes.
        total: Trials.

    Returns:
        `rate`, `low`, `high` and `n`; zeros when `total` is 0.
    """
    if total == 0:
        return {"rate": 0.0, "low": 0.0, "high": 0.0, "n": 0}
    low, high = wilson_interval(hits, total)
    return {"rate": hits / total, "low": low, "high": high, "n": total}


@dataclass
class _Tally:
    """Counts gathered over every game before they become rates.

    Attributes:
        tiles_available: Tiles on the boards, by tile kind.
        tiles_settled: Of those, tiles with an opening settlement on a corner.
        touch_players: Players whose opening touches each tile kind.
        touch_wins: Of those, winners.
        number_available: Number tokens on the boards, by number.
        number_settled: Of those, tokens with an opening settlement beside.
        number_players: Players whose opening touches each number.
        number_wins: Of those, winners.
        robber_moves: Robber moves by tile kind.
        robber_total: All robber moves.
        robber_causes: Robber moves by cause.
        spots_available: Intersections on the boards, by pips.
        spots_picked: Opening settlements, by the pips of their spot.
        spots_won: Of those, settlements of the eventual winner.
        mixes_picked: Opening settlements, by the resources their spot touches.
        mixes_won: Of those, settlements of the eventual winner.
        port_available: Port intersections on the boards, by port kind.
        port_picked: Opening settlements on a port, by port kind.
        port_won: Of those, settlements of the eventual winner.
    """

    tiles_available: Counter = field(default_factory=Counter)
    tiles_settled: Counter = field(default_factory=Counter)
    touch_players: Counter = field(default_factory=Counter)
    touch_wins: Counter = field(default_factory=Counter)
    number_available: Counter = field(default_factory=Counter)
    number_settled: Counter = field(default_factory=Counter)
    number_players: Counter = field(default_factory=Counter)
    number_wins: Counter = field(default_factory=Counter)
    robber_moves: Counter = field(default_factory=Counter)
    robber_total: int = 0
    robber_causes: Counter = field(default_factory=Counter)
    spots_available: Counter = field(default_factory=Counter)
    spots_picked: Counter = field(default_factory=Counter)
    spots_won: Counter = field(default_factory=Counter)
    mixes_picked: Counter = field(default_factory=Counter)
    mixes_won: Counter = field(default_factory=Counter)
    port_available: Counter = field(default_factory=Counter)
    port_picked: Counter = field(default_factory=Counter)
    port_won: Counter = field(default_factory=Counter)


class MapInsightBuilder:
    """Compute the map's statistics from a simulation's tables.

    Attributes:
        games: The `games` table (decided games only are used).
        players: The `players` table.
        robber_moves: The `robber_moves` table, possibly empty.
        bank_trades: The `bank_trades` table, possibly empty.
        topology: Land tiles around each intersection.
    """

    def __init__(
        self,
        games: pl.DataFrame,
        players: pl.DataFrame,
        robber_moves: pl.DataFrame,
        bank_trades: pl.DataFrame,
    ) -> None:
        """Hold the tables and read the board's fixed topology.

        Args:
            games: The `games` table.
            players: The `players` table.
            robber_moves: The `robber_moves` table, possibly empty.
            bank_trades: The `bank_trades` table, possibly empty.
        """
        self.games = games.filter(~pl.col("truncated"))
        self.players = players
        self.robber_moves = robber_moves
        self.bank_trades = bank_trades
        self.topology = node_tiles()

    def build(self) -> dict[str, Any]:
        """Count everything over the decided games and turn it into rates.

        Returns:
            `topology` (node id to adjacent tile keys), `tile_kinds`,
            `numbers`, `spot_pips`, `spot_mixes`, `ports` and `robber`.
        """
        tally = _Tally()
        openings = self._openings()
        robber = self._robber_by_game()
        for game, board_json in self.games.select("game", "board").iter_rows():
            board = json.loads(board_json)
            self._count_game(tally, board, openings.get(game, []), robber.get(game, []))
        return {
            "topology": {str(n): tiles for n, tiles in self.topology.items()},
            "tile_kinds": self._tile_kinds(tally),
            "numbers": self._numbers(tally),
            "spot_pips": self._spot_pips(tally),
            "spot_mixes": self._spot_mixes(tally),
            "ports": self._ports(tally),
            "robber": {
                "moves": tally.robber_total,
                "per_game": tally.robber_total / max(self.games.height, 1),
                "causes": dict(tally.robber_causes),
            },
        }

    def _openings(self) -> dict[int, list[tuple[int, int, bool]]]:
        """Each game's opening settlements.

        Returns:
            Game id to `(opening_1, opening_2, won)` per player.
        """
        openings: dict[int, list[tuple[int, int, bool]]] = defaultdict(list)
        rows = self.players.select("game", "opening_1", "opening_2", "won")
        for game, first, second, won in rows.iter_rows():
            openings[game].append((first, second, won))
        return openings

    def _robber_by_game(self) -> dict[int, list[tuple[str, str]]]:
        """Each game's robber moves.

        Returns:
            Game id to `(tile key, cause)` per move.
        """
        moves: dict[int, list[tuple[str, str]]] = defaultdict(list)
        if self.robber_moves.height:
            rows = self.robber_moves.select("game", "tile", "cause")
            for game, tile, cause in rows.iter_rows():
                moves[game].append((tile, cause))
        return moves

    def _count_game(
        self,
        tally: _Tally,
        board: dict[str, Any],
        openings: list[tuple[int, int, bool]],
        robber: list[tuple[str, str]],
    ) -> None:
        """Add one game's tiles, spots, openings and robber moves to the tally.

        Args:
            tally: Counts so far, updated in place.
            board: The game's board description.
            openings: `(opening_1, opening_2, won)` per player.
            robber: `(tile key, cause)` per robber move.
        """
        tiles = {
            ",".join(map(str, t["coordinate"])): (t["resource"], t["number"])
            for t in board["tiles"]
        }
        port_of = {node: p["resource"] for p in board["ports"] for node in p["nodes"]}
        settled_tiles = set()
        for kind in tiles.values():
            tally.tiles_available[_kind_key(*kind)] += 1
            if kind[1]:
                tally.number_available[kind[1]] += 1
        for node, around in self.topology.items():
            tally.spots_available[_spot_pips(tiles, around)] += 1
            if node in port_of:
                tally.port_available[port_of[node]] += 1
        for first, second, won in openings:
            touched_kinds, touched_numbers = set(), set()
            for node in (first, second):
                if node < 0:
                    continue
                around = self.topology[node]
                settled_tiles.update(around)
                touched_kinds.update(_kind_key(*tiles[c]) for c in around)
                touched_numbers.update(tiles[c][1] for c in around if tiles[c][1])
                pips = _spot_pips(tiles, around)
                tally.spots_picked[pips] += 1
                tally.spots_won[pips] += won
                mix = _spot_mix(tiles, around)
                tally.mixes_picked[mix] += 1
                tally.mixes_won[mix] += won
                if node in port_of:
                    tally.port_picked[port_of[node]] += 1
                    tally.port_won[port_of[node]] += won
            for kind in touched_kinds:
                tally.touch_players[kind] += 1
                tally.touch_wins[kind] += won
            for number in touched_numbers:
                tally.number_players[number] += 1
                tally.number_wins[number] += won
        for coordinate in settled_tiles:
            resource, number = tiles[coordinate]
            tally.tiles_settled[_kind_key(resource, number)] += 1
            if number:
                tally.number_settled[number] += 1
        for coordinate, cause in robber:
            tally.robber_moves[_kind_key(*tiles[coordinate])] += 1
            tally.robber_total += 1
            tally.robber_causes[cause] += 1

    def _tile_kinds(self, tally: _Tally) -> dict[str, dict[str, Any]]:
        """Rates per tile kind.

        Args:
            tally: The counts.

        Returns:
            Kind key (such as `"ORE-8"`) to its resource, number, pips, how
            many appeared, settle rate, win rate of players touching it, and
            robber share and visits per tile.
        """
        kinds = {}
        for key, available in tally.tiles_available.items():
            resource, number = _split_kind(key)
            moves = tally.robber_moves[key]
            kinds[key] = {
                "resource": resource,
                "number": number,
                "pips": PIPS.get(number, 0),
                "available": available,
                "settled": rate(tally.tiles_settled[key], available),
                "touching": rate(tally.touch_wins[key], tally.touch_players[key]),
                "robber_share": moves / max(tally.robber_total, 1),
                "robber_per_tile": moves / available,
            }
        return kinds

    def _numbers(self, tally: _Tally) -> dict[str, dict[str, Any]]:
        """Rates per number token.

        Args:
            tally: The counts.

        Returns:
            Number to its pips, settle rate and the win rate of players
            whose opening touches it.
        """
        return {
            str(number): {
                "pips": PIPS[number],
                "available": available,
                "settled": rate(tally.number_settled[number], available),
                "touching": rate(
                    tally.number_wins[number], tally.number_players[number]
                ),
            }
            for number, available in sorted(tally.number_available.items())
        }

    def _spot_pips(self, tally: _Tally) -> list[dict[str, Any]]:
        """Pick rate and win rate of opening spots, by pips.

        Args:
            tally: The counts.

        Returns:
            One entry per pips value seen, in order.
        """
        return [
            {
                "pips": pips,
                "available": tally.spots_available[pips],
                "picked": tally.spots_picked[pips],
                "pick_rate": tally.spots_picked[pips] / tally.spots_available[pips],
                "win": rate(tally.spots_won[pips], tally.spots_picked[pips]),
            }
            for pips in sorted(tally.spots_available)
        ]

    def _spot_mixes(self, tally: _Tally) -> dict[str, dict[str, Any]]:
        """Win rate of opening settlements by the resources their spot touches.

        Args:
            tally: The counts.

        Returns:
            Mix key (resources joined with `+`, in `RESOURCES` order) to how
            often it was picked and its win rate.
        """
        total = max(sum(tally.mixes_picked.values()), 1)
        return {
            mix: {
                "picked": picked,
                "share": picked / total,
                "win": rate(tally.mixes_won[mix], picked),
            }
            for mix, picked in tally.mixes_picked.most_common()
        }

    def _ports(self, tally: _Tally) -> dict[str, dict[str, Any]]:
        """Opening use of ports, and bank trades by port kind.

        A 2:1 trade must use that resource's port, so 2:1 trades are counted
        by the resource given; 3:1 trades use a generic port.

        Args:
            tally: The counts.

        Returns:
            Port kind (`"ANY"` or a resource) to the pick rate of its spots
            for openings, the openings' win rate, and its trades per game.
        """
        games = max(self.games.height, 1)
        trades: Counter = Counter()
        if self.bank_trades.height:
            rows = self.bank_trades.select("ratio", "give").iter_rows()
            for ratio, give in rows:
                if ratio == 2:
                    trades[give] += 1
                elif ratio == 3:
                    trades["ANY"] += 1
            trades["BANK"] = int((self.bank_trades["ratio"] == 4).sum())
        ports = {
            kind: {
                "spots": available,
                "picked": tally.port_picked[kind],
                "pick_rate": tally.port_picked[kind] / available,
                "win": rate(tally.port_won[kind], tally.port_picked[kind]),
                "trades_per_game": trades[kind] / games,
            }
            for kind, available in tally.port_available.items()
        }
        ports["BANK"] = {"trades_per_game": trades["BANK"] / games}
        return ports


def _kind_key(resource: str, number: int | None) -> str:
    """Name a tile kind.

    Args:
        resource: The tile's resource or `"DESERT"`.
        number: Its number, or `None` for the desert.

    Returns:
        Such as `"ORE-8"` or `"DESERT"`.
    """
    return resource if number is None else f"{resource}-{number}"


def _split_kind(key: str) -> tuple[str, int | None]:
    """Undo `_kind_key`.

    Args:
        key: A tile kind key.

    Returns:
        The resource and number.
    """
    if "-" not in key:
        return key, None
    resource, number = key.split("-")
    return resource, int(number)


def _spot_pips(tiles: dict[str, tuple[str, int | None]], around: list[str]) -> int:
    """Total pips of the tiles around an intersection.

    Args:
        tiles: Tile key to resource and number, for one board.
        around: Keys of the tiles around the intersection.

    Returns:
        The pips.
    """
    return sum(PIPS.get(tiles[c][1], 0) for c in around if tiles[c][1])


def _spot_mix(tiles: dict[str, tuple[str, int | None]], around: list[str]) -> str:
    """The resources an intersection touches.

    Args:
        tiles: Tile key to resource and number, for one board.
        around: Keys of the tiles around the intersection.

    Returns:
        Resources joined with `+`, in `RESOURCES` order; `""` for none.
    """
    present = {tiles[c][0] for c in around}
    return "+".join(r for r in RESOURCES if r in present)
