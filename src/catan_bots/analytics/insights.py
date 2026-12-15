"""Turn simulated games into the numbers the dashboard shows.

`InsightBuilder` reads a simulation's tables (see `simulation`) and builds
one JSON-ready dict per dataset: openings, resources, dice, trades, build
timing, strategy archetypes and a few sample boards. Every win rate comes
with its sample size and a 95% Wilson interval, because in four-player
self-play the baseline is 25% and small groups are noisy.

`write_dataset` saves a dataset under `dashboard/data/` and lists it in
`datasets.json`, so the dashboard can switch between models.
"""

import datetime
import json
import math
from pathlib import Path
from typing import Any

import polars as pl
from catanatron.models.map import CatanMap

from catan_bots.analytics.board_insights import MapInsightBuilder
from catan_bots.analytics.dynamics import DynamicsBuilder, dynamics_takeaways
from catan_bots.analytics.recorder import DEV_CARDS, DICE_SUMS, RESOURCES
from catan_bots.analytics.simulation import load_table
from catan_bots.analytics.whatif import summarize as summarize_whatif
from catan_bots.envs import CatanAECEnv
from catan_bots.training.evaluator import wilson_interval

GAIN_FLOWS = ("produced", "starting", "bank_got", "player_got", "stolen")
GAIN_FLOWS += ("monopoly_got", "plenty_got")
BUILDS = ("road", "settlement", "city", "dev_card", "bank_trade")
ARCHETYPES = {
    "cities": "City builder",
    "expansion": "Expansion & roads",
    "development": "Development cards",
}
PIP_BINS = ((0, 15), (16, 18), (19, 21), (22, 24), (25, 27), (28, 99))
TRADE_BINS = ((0, 0), (1, 2), (3, 5), (6, 9), (10, 999))
SAMPLE_BOARDS = 24
MIN_GROUP = 200
"""Smallest group a takeaway may quote a win rate for."""
ROLL_ODDS = {total: (6 - abs(total - 7)) / 36 for total in DICE_SUMS}


def win_rate(wins: int, games: int) -> dict[str, float]:
    """Summarise a win count with its interval.

    Args:
        wins: Games won.
        games: Games played.

    Returns:
        `rate`, `low`, `high` (95% Wilson) and `n`; rates are 0 when `games`
        is 0.
    """
    if games == 0:
        return {"rate": 0.0, "low": 0.0, "high": 0.0, "n": 0}
    low, high = wilson_interval(wins, games)
    return {"rate": wins / games, "low": low, "high": high, "n": games}


def group_win_rates(
    players: pl.DataFrame, key: str | pl.Expr, order: list[str] | None = None
) -> list[dict]:
    """Win rate of each group of players.

    Args:
        players: Player rows with a boolean `won`.
        key: Column name or expression to group by (aliased `group`).
        order: Group values in display order (such as bin labels); groups
            are sorted by value when omitted.

    Returns:
        One dict per group with `group` and the fields of `win_rate`.
    """
    expression = pl.col(key) if isinstance(key, str) else key
    grouped = (
        players.group_by(expression.alias("group"))
        .agg(pl.col("won").sum().alias("wins"), pl.len().alias("games"))
        .sort("group")
    )
    rows = [
        {"group": row["group"], **win_rate(row["wins"], row["games"])}
        for row in grouped.iter_rows(named=True)
    ]
    if order is not None:
        rank = {value: i for i, value in enumerate(order)}
        rows.sort(key=lambda r: rank.get(r["group"], len(rank)))
    return rows


def bin_labels(bins: tuple[tuple[int, int], ...]) -> list[str]:
    """List the labels `binned` gives, in bin order.

    Args:
        bins: Inclusive `(low, high)` ranges, in order.

    Returns:
        One label per bin.
    """
    return [_bin_label(low, high, bins) for low, high in bins]


def binned(column: str, bins: tuple[tuple[int, int], ...]) -> pl.Expr:
    """Label each value of a column with the bin it falls in.

    Args:
        column: Integer column.
        bins: Inclusive `(low, high)` ranges, in order.

    Returns:
        An expression giving `"low-high"` labels (or `"low+"` for the last
        open-ended bin, `"low"` for single values).
    """
    expression = pl.lit(None, dtype=pl.String)
    for low, high in reversed(bins):
        expression = (
            pl.when(pl.col(column).is_between(low, high))
            .then(pl.lit(_bin_label(low, high, bins)))
            .otherwise(expression)
        )
    return expression


def _bin_label(low: int, high: int, bins: tuple[tuple[int, int], ...]) -> str:
    """Name one bin.

    Args:
        low: Inclusive lower bound.
        high: Inclusive upper bound.
        bins: All bins, to tell whether this is the last.

    Returns:
        A short label such as `"16-18"`, `"28+"` or `"0"`.
    """
    if (low, high) == bins[-1]:
        return f"{low}+"
    return str(low) if low == high else f"{low}-{high}"


class InsightBuilder:
    """Compute the dashboard's numbers from a simulation's tables.

    Attributes:
        games: One row per game.
        players: One row per player and game, with derived columns added.
        trades: One row per completed player trade.
        bank_trades: One row per bank or port trade.
        robber_moves: One row per robber move; empty for simulations
            recorded before robber moves were.
        events: Timeline events (see `timeline`); empty without an
            evaluator.
        snapshots: Timeline snapshots; empty without an evaluator.
        whatif: What-if playout results (see `whatif`); empty without.
    """

    def __init__(
        self,
        games: pl.DataFrame,
        players: pl.DataFrame,
        trades: pl.DataFrame,
        bank_trades: pl.DataFrame,
        robber_moves: pl.DataFrame | None = None,
        events: pl.DataFrame | None = None,
        snapshots: pl.DataFrame | None = None,
        whatif: pl.DataFrame | None = None,
    ) -> None:
        """Hold the tables and add derived player columns.

        Args:
            games: The `games` table.
            players: The `players` table.
            trades: The `trades` table.
            bank_trades: The `bank_trades` table.
            robber_moves: The `robber_moves` table, if recorded.
            events: The timeline `events` table, if recorded.
            snapshots: The timeline `snapshots` table, if recorded.
            whatif: The what-if results table, if played.
        """
        self.games = games
        self.trades = trades
        self.bank_trades = bank_trades
        self.robber_moves = robber_moves if robber_moves is not None else pl.DataFrame()
        self.events = events if events is not None else pl.DataFrame()
        self.snapshots = snapshots if snapshots is not None else pl.DataFrame()
        self.whatif = whatif if whatif is not None else pl.DataFrame()
        self.players = self._derive(players, games, trades)

    @classmethod
    def from_directory(
        cls, directory: Path, whatif: Path | None = None
    ) -> "InsightBuilder":
        """Load a simulation's tables, and what-if results if given.

        Args:
            directory: The simulation's output directory.
            whatif: Directory holding `whatif.parquet`, or `None`.

        Returns:
            The builder.
        """
        return cls(
            games=load_table(directory, "games"),
            players=load_table(directory, "players"),
            trades=load_table(directory, "trades"),
            bank_trades=load_table(directory, "bank_trades"),
            robber_moves=load_table(directory, "robber_moves"),
            events=load_table(directory, "events"),
            snapshots=load_table(directory, "snapshots"),
            whatif=pl.read_parquet(whatif / "whatif.parquet") if whatif else None,
        )

    def build(self, title: str) -> dict[str, Any]:
        """Compute every section.

        Args:
            title: The dataset's display name.

        Returns:
            The dataset as JSON-ready values.
        """
        sections = {
            "overview": self.overview(),
            "openings": self.openings(),
            "board": self.board_conditions(),
            "resources": self.resources(),
            "dice": self.dice(),
            "trades": self.trade_stats(),
            "timeline": self.timeline(),
            "samples": self.sample_boards(),
            "map": MapInsightBuilder(
                self.games, self.players, self.robber_moves, self.bank_trades
            ).build(),
        }
        if self.events.height and self.snapshots.height:
            dynamics = self.dynamics().build(self.sample_game_ids())
            if self.whatif.height:
                by_game, summary = summarize_whatif(self.whatif)
                for replay in dynamics["replays"]:
                    replay["whatif"] = by_game.get(replay["game"], [])
                dynamics["whatif"] = summary
            sections["dynamics"] = dynamics
            sections["insights"] = dynamics_takeaways(dynamics)
        return {
            "meta": self.meta(title),
            "takeaways": takeaways(sections),
            **sections,
        }

    def dynamics(self) -> DynamicsBuilder:
        """Calibrate and annotate the timeline tables.

        Returns:
            The dynamics builder for this simulation.
        """
        return DynamicsBuilder(self.games, self.players, self.events, self.snapshots)

    def sample_game_ids(self) -> list[int]:
        """The decided games drawn as sample boards and replays.

        Returns:
            The first `SAMPLE_BOARDS` decided games.
        """
        return (
            self.games.filter(~pl.col("truncated"))
            .head(SAMPLE_BOARDS)["game"]
            .to_list()
        )

    def meta(self, title: str) -> dict[str, Any]:
        """Describe the dataset.

        Args:
            title: The dataset's display name.

        Returns:
            Title, game counts, mean and median length, agents and date.
        """
        games = self.games
        return {
            "title": title,
            "games": games.height,
            "decided": int((~games["truncated"]).sum()),
            "mean_turns": float(games["turns"].mean()),
            "median_turns": float(games["turns"].median()),
            "agents": sorted(self.players["agent"].unique().to_list()),
            "generated": datetime.date.today().isoformat(),
            "chance": 1 / 4,
        }

    def overview(self) -> dict[str, Any]:
        """Game length, seat advantage, where winners' points come from, and archetypes.

        Returns:
            `turns` (histogram in 10-turn bins), `seats` (win rate by play
            order), `vp_sources` (mean points by source, winners and others)
            and `archetypes`.
        """
        decided = self.decided_players()
        turns = (
            self.games.group_by((pl.col("turns") // 10 * 10).alias("bin"))
            .len()
            .sort("bin")
        )
        return {
            "turns": [{"bin": b, "games": n} for b, n in turns.iter_rows()],
            "seats": group_win_rates(decided, pl.col("seat") + 1),
            "vp_sources": self._vp_sources(decided),
            "archetypes": self._archetypes(decided),
        }

    def openings(self) -> dict[str, Any]:
        """How the opening placement relates to winning.

        Returns:
            Win rate by total opening pips, by number of distinct resources,
            by resource combination, by touching a 6 or 8 and by port; the
            mean pips per resource of winners and everyone; and the mean
            pips of the first and second settlement.
        """
        p = self.decided_players()
        combos = group_win_rates(p, "opening_resources")
        floor = max(50, p.height // 500)
        frequent = [c for c in combos if c["n"] >= floor]
        return {
            "pips": group_win_rates(
                p, binned("opening_pips", PIP_BINS), bin_labels(PIP_BINS)
            ),
            "diversity": group_win_rates(p, "opening_diversity"),
            "combos_common": sorted(frequent, key=lambda c: -c["n"])[:12],
            "combos_best": sorted(frequent, key=lambda c: -c["rate"])[:10],
            "six_eight": group_win_rates(p, "opening_6_or_8"),
            "ports": group_win_rates(p, "opening_port"),
            "resource_pips": self._means_by_outcome(
                p, [f"opening_pips_{r}" for r in RESOURCES], RESOURCES
            ),
            "settlement_pips": {
                "first": float(p["opening_1_pips"].mean()),
                "second": float(p["opening_2_pips"].mean()),
            },
            "pips_by_seat": [
                {"seat": s + 1, "pips": float(v)}
                for s, v in p.group_by("seat")
                .agg(pl.col("opening_pips").mean())
                .sort("seat")
                .iter_rows()
            ],
        }

    def board_conditions(self) -> dict[str, Any]:
        """What winners do differently depending on which resource is scarce.

        Returns:
            `scarce` with one entry per scarce resource: how many games, the
            win rate of openings that touch it and that do not, and how much
            more of each resource winners' openings hold than everyone's.
        """
        p = self.decided_players()
        entries = []
        for scarce in RESOURCES:
            group = p.filter(pl.col("scarce_resource") == scarce)
            if group.height == 0:
                continue
            touches = group[f"opening_pips_{scarce}"] > 0
            winners = group.filter(pl.col("won"))
            entries.append(
                {
                    "resource": scarce,
                    "games": group.height // 4,
                    "touching": win_rate(
                        int(group.filter(touches)["won"].sum()), int(touches.sum())
                    ),
                    "missing": win_rate(
                        int(group.filter(~touches)["won"].sum()), int((~touches).sum())
                    ),
                    "winner_lift": {
                        r: float(
                            winners[f"opening_pips_{r}"].mean()
                            - group[f"opening_pips_{r}"].mean()
                        )
                        for r in RESOURCES
                    },
                }
            )
        return {"scarce": entries}

    def resources(self) -> dict[str, Any]:
        """Production, income sources, spending and bank trades.

        Returns:
            `produced` (mean per resource, winners and others), `income`
            (mean cards per source), `builds` (mean builds per kind),
            `bank_matrix` (give by get counts), `bank_ratios`, `stolen` (by
            resource) and `production_rank` (win rate by rank within the
            game, 1 = most cards produced).
        """
        p = self.decided_players()
        bank = self.bank_trades
        matrix = {give: {get: 0 for get in RESOURCES} for give in RESOURCES}
        ratios: list[tuple[int, int]] = []
        if bank.height:
            for give, get, n in bank.group_by("give", "get").len().iter_rows():
                matrix[give][get] = n
            ratios = list(bank.group_by("ratio").len().sort("ratio").iter_rows())
        return {
            "produced": self._means_by_outcome(
                p, [f"produced_{r}" for r in RESOURCES], RESOURCES
            ),
            "income": self._means_by_outcome(
                p, [f"total_{flow}" for flow in GAIN_FLOWS], GAIN_FLOWS
            ),
            "builds": self._means_by_outcome(
                p, [f"built_{kind}" for kind in BUILDS], BUILDS
            ),
            "bank_matrix": matrix,
            "bank_ratios": [{"ratio": r, "trades": n} for r, n in ratios],
            "stolen": {r: int(p[f"stolen_{r}"].sum()) for r in RESOURCES},
            "production_rank": group_win_rates(p, "production_rank"),
        }

    def dice(self) -> dict[str, Any]:
        """How often each total was rolled.

        Returns:
            `rolls` (observed share and expected odds per total), `per_game`
            (mean rolls) and `sevens` (mean sevens per game).
        """
        counts = {t: int(self.games[f"rolled_{t}"].sum()) for t in DICE_SUMS}
        total = sum(counts.values()) or 1
        return {
            "rolls": [
                {
                    "total": t,
                    "count": counts[t],
                    "share": counts[t] / total,
                    "expected": ROLL_ODDS[t],
                }
                for t in DICE_SUMS
            ],
            "per_game": total / max(self.games.height, 1),
            "sevens": counts[7] / max(self.games.height, 1),
        }

    def trade_stats(self) -> dict[str, Any]:
        """Player-to-player trading.

        Returns:
            Offers and completed trades per game, the most common trades,
            a matrix of resources given against resources received, win rate
            by trades made, and how often the proposer or the partner of a
            trade went on to win.
        """
        trades = self.trades
        games = max(self.games.height, 1)
        offers = int(self.games["offers"].sum())
        common = (
            trades.group_by("give", "want").len().sort("len", descending=True).head(15)
            if trades.height
            else trades
        )
        return {
            "offers_per_game": offers / games,
            "trades_per_game": trades.height / games,
            "completion": trades.height / offers if offers else 0.0,
            "common": [
                {"give": g, "want": w, "count": n} for g, w, n in common.iter_rows()
            ],
            "matrix": self._trade_matrix(),
            "by_count": group_win_rates(
                self.decided_players(),
                binned("player_trades", TRADE_BINS),
                bin_labels(TRADE_BINS),
            ),
            "who_wins": self._trade_winners(),
        }

    def timeline(self) -> dict[str, Any]:
        """When players first build each thing, and their development cards.

        Returns:
            `first` (per build kind: share who built one and mean turn of
            the first, winners and others) and `dev_cards` (mean bought and
            played by type, winners and others).
        """
        p = self.decided_players()
        first = []
        for kind in BUILDS:
            column = f"first_{kind}_turn"
            entry: dict[str, Any] = {"kind": kind}
            for label, group in self._outcomes(p):
                built = group.filter(pl.col(column) >= 0)
                entry[label] = {
                    "share": built.height / max(group.height, 1),
                    "turn": float(built[column].mean()) if built.height else None,
                }
            first.append(entry)
        cards = ["built_dev_card"] + [f"played_{c}" for c in DEV_CARDS[:-1]]
        return {
            "first": first,
            "dev_cards": self._means_by_outcome(
                p, cards + ["vp_cards"], ("bought", *DEV_CARDS[:-1], "VICTORY_POINT")
            ),
        }

    def sample_boards(self) -> dict[str, Any]:
        """A few decided games to draw: board, openings and result.

        Returns:
            `geometry` (tile centres and node positions, shared by every
            board) and `games`.
        """
        decided = self.games.filter(pl.col("game").is_in(self.sample_game_ids()))
        players = self.players.filter(pl.col("game").is_in(decided["game"].implode()))
        games = []
        for row in decided.iter_rows(named=True):
            seats = players.filter(pl.col("game") == row["game"]).sort("seat")
            games.append(
                {
                    "game": row["game"],
                    "turns": row["turns"],
                    "board": json.loads(row["board"]),
                    "players": [
                        {
                            key: p[key]
                            for key in (
                                "seat",
                                "color",
                                "won",
                                "victory_points",
                                "opening_1",
                                "opening_2",
                                "opening_pips",
                                "opening_resources",
                                "cities",
                                "settlements",
                                "largest_army",
                                "longest_road",
                                "vp_cards",
                            )
                        }
                        for p in seats.iter_rows(named=True)
                    ],
                }
            )
        return {"geometry": board_geometry(), "games": games}

    def decided_players(self) -> pl.DataFrame:
        """Player rows from games someone won.

        Returns:
            The rows; truncated games are left out of every win rate.
        """
        return self.players.filter(~pl.col("truncated"))

    @staticmethod
    def _derive(
        players: pl.DataFrame, games: pl.DataFrame, trades: pl.DataFrame
    ) -> pl.DataFrame:
        """Add the columns the sections group by.

        Args:
            players: The `players` table.
            games: The `games` table.
            trades: The `trades` table.

        Returns:
            Players with `truncated`, `scarce_resource`, `opening_diversity`,
            `total_<flow>`, `production_rank`, `player_trades` and
            `archetype` added.
        """
        produced = pl.sum_horizontal(pl.col(f"produced_{r}") for r in RESOURCES)
        players = players.join(
            games.select("game", "truncated", "scarce_resource"), on="game"
        ).with_columns(
            opening_diversity=pl.sum_horizontal(
                (pl.col(f"opening_pips_{r}") > 0).cast(pl.Int32) for r in RESOURCES
            ),
            **{
                f"total_{flow}": pl.sum_horizontal(
                    pl.col(f"{flow}_{r}") for r in RESOURCES
                )
                for flow in GAIN_FLOWS
            },
            production_rank=produced.rank("min", descending=True)
            .over("game")
            .cast(pl.Int32),
            archetype=_archetype(),
        )
        return players.join(
            _trade_counts(trades), on=["game", "seat"], how="left"
        ).with_columns(pl.col("player_trades").fill_null(0))

    @staticmethod
    def _outcomes(players: pl.DataFrame) -> list[tuple[str, pl.DataFrame]]:
        """Split players into winners and the rest.

        Args:
            players: Player rows.

        Returns:
            `("winners", ...)` and `("others", ...)`.
        """
        return [
            ("winners", players.filter(pl.col("won"))),
            ("others", players.filter(~pl.col("won"))),
        ]

    def _means_by_outcome(
        self, players: pl.DataFrame, columns: list[str], names: tuple[str, ...]
    ) -> list[dict[str, Any]]:
        """Mean of several columns for winners and for the rest.

        Args:
            players: Player rows.
            columns: Columns to average.
            names: A display key per column.

        Returns:
            One dict per column: `name`, `winners`, `others`.
        """
        outcomes = self._outcomes(players)
        return [
            {
                "name": name,
                **{
                    label: float(group[column].mean()) if group.height else 0.0
                    for label, group in outcomes
                },
            }
            for column, name in zip(columns, names)
        ]

    def _vp_sources(self, players: pl.DataFrame) -> list[dict[str, Any]]:
        """Mean victory points by source, winners and others.

        Args:
            players: Player rows from decided games.

        Returns:
            One dict per source: `name`, `winners`, `others`.
        """
        sources = players.with_columns(
            vp_settlements=pl.col("settlements"),
            vp_cities=2 * pl.col("cities"),
            vp_road=2 * pl.col("longest_road").cast(pl.Int32),
            vp_army=2 * pl.col("largest_army").cast(pl.Int32),
        )
        names = ("Settlements", "Cities", "Longest road", "Largest army", "VP cards")
        columns = ["vp_settlements", "vp_cities", "vp_road", "vp_army", "vp_cards"]
        return self._means_by_outcome(sources, columns, names)

    def _archetypes(self, players: pl.DataFrame) -> list[dict[str, Any]]:
        """How often each strategy archetype wins, and its share of winners.

        Args:
            players: Player rows from decided games.

        Returns:
            One dict per archetype: `name`, `label`, `share_of_winners` and
            its win rate.
        """
        winners = max(int(players["won"].sum()), 1)
        rates = {r["group"]: r for r in group_win_rates(players, "archetype")}
        return [
            {
                "name": name,
                "label": label,
                "share_of_winners": int(
                    players.filter(pl.col("won") & (pl.col("archetype") == name)).height
                )
                / winners,
                **{
                    k: v
                    for k, v in rates.get(name, win_rate(0, 0)).items()
                    if k != "group"
                },
            }
            for name, label in ARCHETYPES.items()
        ]

    def _trade_matrix(self) -> dict[str, dict[str, int]]:
        """Count resources the proposer gave against resources it received.

        Each card in an offer counts once against each card on the other
        side.

        Returns:
            Resource given to resource received to count.
        """
        matrix = {give: {want: 0 for want in RESOURCES} for give in RESOURCES}
        if self.trades.height == 0:
            return matrix
        for give, want, n in self.trades.group_by("give", "want").len().iter_rows():
            for g in give.split("+"):
                for w in want.split("+"):
                    matrix[g][w] += n
        return matrix

    def _trade_winners(self) -> dict[str, float]:
        """How often each side of a completed trade went on to win the game.

        Returns:
            Shares of decided-game trades won by the proposer and the partner.
        """
        if self.trades.height == 0:
            return {"proposer": 0.0, "partner": 0.0, "trades": 0}
        trades = self.trades.join(
            self.games.select("game", "winner_seat"), on="game"
        ).filter(pl.col("winner_seat") >= 0)
        if trades.height == 0:
            return {"proposer": 0.0, "partner": 0.0, "trades": 0}
        return {
            "proposer": float(
                (trades["proposer_seat"] == trades["winner_seat"]).mean()
            ),
            "partner": float((trades["partner_seat"] == trades["winner_seat"]).mean()),
            "trades": trades.height,
        }


def takeaways(sections: dict[str, Any]) -> list[dict[str, str]]:
    """Write the headline findings as short sentences.

    Each finding compares win rates or averages already in the sections and
    is skipped when its groups are too small (`MIN_GROUP` players). The
    wording describes what winners did, not what causes a win: in
    self-play every seat runs the same policy.

    Args:
        sections: The built sections, keyed as in `InsightBuilder.build`.

    Returns:
        Findings with `section`, `headline` and `detail`.
    """
    findings = [
        _pips_takeaway(sections["openings"]["pips"]),
        _seat_takeaway(sections["overview"]["seats"]),
        _rank_takeaway(sections["resources"]["production_rank"]),
        _diversity_takeaway(sections["openings"]["diversity"]),
        _six_eight_takeaway(sections["openings"]["six_eight"]),
        _gap_takeaway(
            "overview",
            sections["overview"]["vp_sources"],
            "points from",
        ),
        _cards_takeaway(sections["timeline"]["dev_cards"]),
        _trade_takeaway(sections["trades"]["by_count"]),
    ]
    return [f for f in findings if f is not None]


def _sized(groups: list[dict]) -> list[dict]:
    """Keep groups large enough to quote.

    Args:
        groups: Win-rate groups.

    Returns:
        Those with at least `MIN_GROUP` players.
    """
    return [g for g in groups if g["n"] >= MIN_GROUP]


def _percent(rate: float) -> str:
    """Format a rate as a whole percentage.

    Args:
        rate: A share between 0 and 1.

    Returns:
        Such as `"34%"`.
    """
    return f"{100 * rate:.0f}%"


def _pips_takeaway(groups: list[dict]) -> dict[str, str] | None:
    """Compare the best and worst opening-pip ranges.

    Args:
        groups: Win rate by opening-pip range.

    Returns:
        The finding, or `None` if fewer than two ranges are large enough.
    """
    sized = _sized(groups)
    if len(sized) < 2:
        return None
    best = max(sized, key=lambda g: g["rate"])
    worst = min(sized, key=lambda g: g["rate"])
    return {
        "section": "openings",
        "headline": f"Open on {best['group']} pips",
        "detail": (
            f"Players whose two opening settlements touched {best['group']} dice "
            f"pips won {_percent(best['rate'])} of games; at {worst['group']} pips, "
            f"{_percent(worst['rate'])}."
        ),
    }


def _seat_takeaway(groups: list[dict]) -> dict[str, str] | None:
    """Describe the first player's edge.

    Args:
        groups: Win rate by seat, seat 1 first.

    Returns:
        The finding, or `None` without seats.
    """
    if not groups:
        return None
    first, last = groups[0], groups[-1]
    return {
        "section": "overview",
        "headline": "Going first is worth it",
        "detail": (
            f"The first player won {_percent(first['rate'])} of games and the "
            f"last {_percent(last['rate'])}, against 25% for an even split."
        ),
    }


def _rank_takeaway(groups: list[dict]) -> dict[str, str] | None:
    """Describe how often the biggest producer wins.

    Args:
        groups: Win rate by production rank, rank 1 first.

    Returns:
        The finding, or `None` without ranks.
    """
    if not groups:
        return None
    return {
        "section": "resources",
        "headline": "Production wins games",
        "detail": (
            f"The player who collected the most cards from dice rolls won "
            f"{_percent(groups[0]['rate'])} of games."
        ),
    }


def _diversity_takeaway(groups: list[dict]) -> dict[str, str] | None:
    """Compare openings by how many resources they touch.

    Args:
        groups: Win rate by number of distinct opening resources.

    Returns:
        The finding, or `None` if fewer than two groups are large enough.
    """
    sized = _sized(groups)
    if len(sized) < 2:
        return None
    best = max(sized, key=lambda g: g["rate"])
    fewest = min(sized, key=lambda g: g["group"])
    return {
        "section": "openings",
        "headline": f"Cover {best['group']} resources from the start",
        "detail": (
            f"Openings touching {best['group']} different resources won "
            f"{_percent(best['rate'])}; those touching {fewest['group']}, "
            f"{_percent(fewest['rate'])}."
        ),
    }


def _six_eight_takeaway(groups: list[dict]) -> dict[str, str] | None:
    """Compare openings with and without a 6 or 8.

    Args:
        groups: Win rate grouped by touching a 6 or 8 (False, True).

    Returns:
        The finding, or `None` unless both groups are large enough.
    """
    by_value = {g["group"]: g for g in _sized(groups)}
    if True not in by_value or False not in by_value:
        return None
    return {
        "section": "openings",
        "headline": "Sit on a 6 or an 8",
        "detail": (
            f"Openings on a 6 or 8 won {_percent(by_value[True]['rate'])}; "
            f"openings on neither, {_percent(by_value[False]['rate'])}."
        ),
    }


def _gap_takeaway(section: str, rows: list[dict], phrase: str) -> dict[str, str] | None:
    """Name the victory-point source where winners lead others most.

    Args:
        section: The section the rows come from.
        rows: Mean points by source, winners and others.
        phrase: Words before the source's name.

    Returns:
        The finding, or `None` without rows.
    """
    if not rows:
        return None
    top = max(rows, key=lambda r: r["winners"] - r["others"])
    return {
        "section": section,
        "headline": f"Winners pull ahead on {top['name'].lower()}",
        "detail": (
            f"Winners averaged {top['winners']:.1f} {phrase} "
            f"{top['name'].lower()}, against {top['others']:.1f} for everyone "
            f"else: the biggest gap of any source."
        ),
    }


def _cards_takeaway(rows: list[dict]) -> dict[str, str] | None:
    """Compare development cards bought by winners and others.

    Args:
        rows: Mean development cards bought and played, winners and others.

    Returns:
        The finding, or `None` without a `bought` row.
    """
    bought = next((r for r in rows if r["name"] == "bought"), None)
    if bought is None:
        return None
    return {
        "section": "timeline",
        "headline": "Buy development cards",
        "detail": (
            f"Winners bought {bought['winners']:.1f} development cards a game; "
            f"everyone else, {bought['others']:.1f}."
        ),
    }


def _trade_takeaway(groups: list[dict]) -> dict[str, str] | None:
    """Compare players by how many trades they completed.

    Args:
        groups: Win rate by completed-trade range.

    Returns:
        The finding, or `None` if fewer than two ranges are large enough.
    """
    sized = _sized(groups)
    if len(sized) < 2:
        return None
    best = max(sized, key=lambda g: g["rate"])
    worst = min(sized, key=lambda g: g["rate"])
    return {
        "section": "trades",
        "headline": f"Trade: {best['group']} deals a game",
        "detail": (
            f"Players who completed {best['group']} trades won "
            f"{_percent(best['rate'])}; with {worst['group']}, "
            f"{_percent(worst['rate'])}."
        ),
    }


def _archetype() -> pl.Expr:
    """Classify each player's strategy by where their points came from.

    `cities` scores 2 per city, `expansion` 1 per settlement plus 2 for
    Longest Road, `development` 1 per VP card plus 2 for Largest Army. The
    largest score names the archetype; ties go to the earlier name.

    Returns:
        An expression giving `"cities"`, `"expansion"` or `"development"`.
    """
    cities = 2 * pl.col("cities")
    expansion = pl.col("settlements") + 2 * pl.col("longest_road").cast(pl.Int32)
    development = pl.col("vp_cards") + 2 * pl.col("largest_army").cast(pl.Int32)
    return (
        pl.when((cities >= expansion) & (cities >= development))
        .then(pl.lit("cities"))
        .when(expansion >= development)
        .then(pl.lit("expansion"))
        .otherwise(pl.lit("development"))
    )


def _trade_counts(trades: pl.DataFrame) -> pl.DataFrame:
    """Completed trades per player, as proposer or partner.

    Args:
        trades: The `trades` table.

    Returns:
        Columns `game`, `seat` and `player_trades`.
    """
    if trades.height == 0:
        return pl.DataFrame(
            schema={"game": pl.Int64, "seat": pl.Int64, "player_trades": pl.UInt32}
        )
    sides = pl.concat(
        [
            trades.select("game", pl.col("proposer_seat").alias("seat")),
            trades.select("game", pl.col("partner_seat").alias("seat")),
        ]
    )
    return sides.group_by("game", "seat").agg(pl.len().alias("player_trades"))


def board_geometry() -> dict[str, Any]:
    """Positions for drawing the base board, in hex-size units.

    Tiles are pointy-topped. A tile at cube coordinate `(x, y, z)` is
    centred at `(sqrt(3) * (x + z / 2), 1.5 * z)`; its corners sit at unit
    distance, NORTH straight up. Node positions are read from each tile's
    corner names, so they are the same from every tile that shares them.

    Returns:
        `tiles` (cube coordinate key `"x,y,z"` to centre) and `nodes` (node
        id to position).
    """
    env = CatanAECEnv()
    env.reset(seed=0)
    catan_map: CatanMap = env.game.state.board.map
    angles = {
        "NORTH": -90,
        "NORTHEAST": -30,
        "SOUTHEAST": 30,
        "SOUTH": 90,
        "SOUTHWEST": 150,
        "NORTHWEST": 210,
    }
    tiles, nodes = {}, {}
    for (x, y, z), tile in catan_map.land_tiles.items():
        cx, cy = math.sqrt(3) * (x + z / 2), 1.5 * z
        tiles[f"{x},{y},{z}"] = [round(cx, 4), round(cy, 4)]
        for ref, node in tile.nodes.items():
            angle = math.radians(angles[ref.value])
            nodes[str(node)] = [
                round(cx + math.cos(angle), 4),
                round(cy + math.sin(angle), 4),
            ]
    return {"tiles": tiles, "nodes": nodes}


def write_dataset(directory: Path, name: str, insights: dict[str, Any]) -> Path:
    """Save a dataset and list it in `datasets.json`.

    Args:
        directory: The dashboard's data directory.
        name: The dataset's id, used as its file name.
        insights: The dataset from `InsightBuilder.build`.

    Returns:
        The dataset's path.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    path.write_text(json.dumps(insights, separators=(",", ":")))
    index_path = directory / "datasets.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else []
    index = [entry for entry in index if entry["name"] != name]
    meta = insights["meta"]
    index.append(
        {
            "name": name,
            "title": meta["title"],
            "games": meta["games"],
            "generated": meta["generated"],
        }
    )
    index_path.write_text(json.dumps(index, indent=2) + "\n")
    return path
