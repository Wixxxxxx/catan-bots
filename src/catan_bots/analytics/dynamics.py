"""How games are won: win probability through each game, and what moved it.

Built on the `events` and `snapshots` tables that `timeline.TimelineWatcher`
records. `WinCalibration` turns the policy's raw value estimates into win
probabilities that sum to one across the table; everything else measures
changes in those probabilities:

- `impact`: how much each kind of event (a city, a knight, a steal, a roll)
  moves the actor's and the victim's chances, by stage of the game;
- `turning_points`: lead changes and the decisive moment of each game;
- `resource_values`: what one more card of each resource is worth, by the
  network's own valuation, against what producing it actually predicted;
- `pivots`: when players switch to Longest Road or Largest Army and what
  their position looked like, and building versus trading by stage;
- `comebacks`: how the winner's chances evolved, and how wins from behind
  and from later seats happened;
- `next_moves`: from a position of a given stage, score and chance, which
  next build the eventual winners chose.

All are associations within self-play of one policy, measured on its own
games; the probabilities are the network's, calibrated on outcomes.
"""

from typing import Any

import numpy as np
import polars as pl

from catan_bots.analytics.recorder import RESOURCES

SEATS = 4
STAGES = ((0, 20), (20, 40), (40, 60), (60, 80), (80, 999))
CHOICES = {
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
"""Event kinds a player chooses; rolls and discards are luck."""


def stage_label(turn: int) -> str:
    """Name the stage a turn falls in.

    Args:
        turn: Game turn.

    Returns:
        Such as `"20-39"` or `"80+"`.
    """
    for low, high in STAGES:
        if low <= turn < high:
            return f"{low}+" if high == 999 else f"{low}-{high - 1}"
    return "80+"


def stage_expr(column: str = "turn") -> pl.Expr:
    """A polars expression naming each row's stage.

    Args:
        column: The turn column.

    Returns:
        The stage label expression.
    """
    expression = pl.lit("80+")
    for low, high in reversed(STAGES[:-1]):
        expression = (
            pl.when(pl.col(column) < high)
            .then(pl.lit(f"{low}-{high - 1}"))
            .otherwise(expression)
        )
    return expression


def isotonic(x: np.ndarray, y: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit a non-decreasing step map from x to the mean of y, by quantile bins.

    Bin means are merged by pool-adjacent-violators until they never fall.

    Args:
        x: Scores.
        y: Outcomes in [0, 1].
        bins: Quantile bins.

    Returns:
        Bin centres (mean x) and fitted rates, for `np.interp`.
    """
    edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
    index = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    centres, rates, weights = [], [], []
    for b in range(len(edges) - 1):
        mask = index == b
        if mask.any():
            centres.append(x[mask].mean())
            rates.append(y[mask].mean())
            weights.append(mask.sum())
    blocks = [[c, r, w] for c, r, w in zip(centres, rates, weights)]
    merged: list[list[float]] = []
    for block in blocks:
        merged.append(block)
        while len(merged) > 1 and merged[-2][1] > merged[-1][1]:
            (c1, r1, w1), (c2, r2, w2) = merged[-2], merged[-1]
            w = w1 + w2
            merged[-2:] = [[(c1 * w1 + c2 * w2) / w, (r1 * w1 + r2 * w2) / w, w]]
    return np.array([m[0] for m in merged]), np.array([m[1] for m in merged])


class WinCalibration:
    """Map raw values and victory points to win probabilities.

    The policy was trained on a shaped return: its value is roughly the
    discounted outcome minus a tenth of the seat's own victory points. So
    the score `x = value + vp / 10` is mapped to an absolute win
    probability (`absolute`), the four seats' probabilities are divided by
    their sum, and the shares are recalibrated (`shares`), giving
    probabilities that sum to about one.

    Attributes:
        absolute: Bin centres and rates from score to win probability.
        shares: Bin centres and rates from normalised share to probability.
        report: Brier scores and reliability on held-out games.
    """

    def __init__(self, snapshots: pl.DataFrame, outcomes: pl.DataFrame) -> None:
        """Fit on turn-start snapshots of decided games.

        Odd-numbered games are held out to measure the fit; the final maps
        are refitted on every game.

        Args:
            snapshots: `snapshots` rows (game, turn, seat, value, vp).
            outcomes: `game`, `seat` and `won` per player of decided games.
        """
        data = snapshots.join(outcomes, on=["game", "seat"]).sort(
            "game", "turn", "seat"
        )
        x = (data["value"] + data["vp"] / 10).to_numpy()
        y = data["won"].cast(pl.Float64).to_numpy()
        keys = (data["game"] * 10_000 + data["turn"]).to_numpy()
        held_out = (data["game"] % 2 == 1).to_numpy()
        self.absolute, self.shares = self._fit(
            x[~held_out], y[~held_out], keys[~held_out]
        )
        self.report = self._report(data, x, y, keys, held_out)
        self.absolute, self.shares = self._fit(x, y, keys)

    def _fit(
        self, x: np.ndarray, y: np.ndarray, keys: np.ndarray
    ) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
        """Fit both maps.

        Args:
            x: Scores.
            y: Outcomes.
            keys: One key per evaluation point (game and turn), shared by
                its four seats, for normalising.

        Returns:
            The absolute and share maps.
        """
        absolute = isotonic(x, y, 60)
        shares = _normalise(np.interp(x, *absolute), keys)
        return absolute, isotonic(shares, y, 40)

    def probabilities(self, x: np.ndarray, keys: np.ndarray) -> np.ndarray:
        """Calibrated, normalised win probabilities.

        Args:
            x: Scores `value + vp / 10`, one per seat and evaluation point.
            keys: Evaluation point of each score; its seats are normalised
                together.

        Returns:
            Probabilities, the same shape as `x`.
        """
        share = _normalise(np.interp(x, *self.absolute), keys)
        return np.interp(share, *self.shares)

    def card_value(self, x: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """Change in absolute win probability from a change in raw value.

        Args:
            x: Scores now.
            delta: Change in raw value (such as from one more card).

        Returns:
            Change in win probability.
        """
        return np.interp(x + delta, *self.absolute) - np.interp(x, *self.absolute)

    def _report(
        self,
        data: pl.DataFrame,
        x: np.ndarray,
        y: np.ndarray,
        keys: np.ndarray,
        held_out: np.ndarray,
    ) -> dict[str, Any]:
        """Score the maps fitted on even games against odd games.

        Args:
            data: The joined snapshots.
            x: Scores.
            y: Outcomes.
            keys: Evaluation point keys.
            held_out: Which rows are from held-out games.

        Returns:
            Brier scores of the calibrated model, of victory points and turn
            alone, and of a flat 25%, by stage; and a reliability table.
        """
        p = self.probabilities(x[held_out], keys[held_out])
        y_test = y[held_out]
        turns = data["turn"].to_numpy()[held_out]
        baseline = _vp_turn_baseline(data, held_out)
        stages = []
        for low, high in STAGES:
            m = (turns >= low) & (turns < high)
            if m.sum():
                stages.append(
                    {
                        "stage": stage_label(low),
                        "model": float(np.mean((p[m] - y_test[m]) ** 2)),
                        "vp_turn": float(np.mean((baseline[m] - y_test[m]) ** 2)),
                        "flat": float(np.mean((0.25 - y_test[m]) ** 2)),
                        "n": int(m.sum()),
                    }
                )
        reliability = []
        for low in np.arange(0, 1, 0.1):
            m = (p >= low) & (p < low + 0.1)
            if m.sum() >= 30:
                reliability.append(
                    {
                        "predicted": float(p[m].mean()),
                        "observed": float(y_test[m].mean()),
                        "n": int(m.sum()),
                    }
                )
        return {
            "brier": float(np.mean((p - y_test) ** 2)),
            "brier_vp_turn": float(np.mean((baseline - y_test) ** 2)),
            "brier_flat": float(np.mean((0.25 - y_test) ** 2)),
            "stages": stages,
            "reliability": reliability,
        }


def _normalise(p: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Divide each probability by the sum over its evaluation point.

    Args:
        p: Probabilities.
        keys: Evaluation point of each.

    Returns:
        Shares that sum to one within each key.
    """
    _, inverse = np.unique(keys, return_inverse=True)
    sums = np.bincount(inverse, weights=p)
    return p / np.maximum(sums[inverse], 1e-9)


def _vp_turn_baseline(data: pl.DataFrame, held_out: np.ndarray) -> np.ndarray:
    """Win rate by victory points and 10-turn bucket, fitted on training games.

    Args:
        data: Snapshots joined with outcomes.
        held_out: Which rows are held out.

    Returns:
        The baseline's probability for each held-out row.
    """
    keyed = data.with_columns(
        key=pl.col("vp") * 100 + (pl.col("turn") // 10).clip(0, 20),
        held=pl.Series(held_out),
    )
    table = (
        keyed.filter(~pl.col("held"))
        .group_by("key")
        .agg(pl.col("won").cast(pl.Float64).mean().alias("rate"))
    )
    test = keyed.filter(pl.col("held")).join(table, on="key", how="left")
    return test["rate"].fill_null(0.25).to_numpy()


class DynamicsBuilder:
    """Compute every dynamics section from a simulation's tables.

    Attributes:
        calibration: The fitted win-probability map.
        events: Event rows of decided games, with `p_before_<seat>`,
            `p_after_<seat>`, `stage`, `actor_delta` and `other_delta` added.
        snapshots: Snapshot rows of decided games, with `p`, `x`, `stage`
            and `won` added.
        games: The `games` table of decided games.
        players: The `players` table of decided games.
    """

    def __init__(
        self,
        games: pl.DataFrame,
        players: pl.DataFrame,
        events: pl.DataFrame,
        snapshots: pl.DataFrame,
    ) -> None:
        """Calibrate and annotate the timeline tables.

        Args:
            games: The `games` table.
            players: The `players` table.
            events: The `events` table.
            snapshots: The `snapshots` table.
        """
        self.games = games.filter(~pl.col("truncated"))
        decided = self.games.select("game", "winner_seat")
        self.players = players.join(decided.select("game"), on="game")
        outcomes = self.players.select("game", "seat", "won")
        snapshots = snapshots.join(decided.select("game"), on="game")
        self.calibration = WinCalibration(snapshots, outcomes)
        self.snapshots = self._annotate_snapshots(snapshots, outcomes)
        self.events = self._annotate_events(events.join(decided, on="game"))

    # ---------- annotation ----------

    def _annotate_snapshots(
        self, snapshots: pl.DataFrame, outcomes: pl.DataFrame
    ) -> pl.DataFrame:
        """Add calibrated probabilities, stages and outcomes to snapshots.

        Args:
            snapshots: Snapshot rows of decided games.
            outcomes: `game`, `seat`, `won`.

        Returns:
            The rows with `x`, `p`, `stage` and `won`.
        """
        data = snapshots.join(outcomes, on=["game", "seat"]).sort(
            "game", "turn", "seat"
        )
        x = (data["value"] + data["vp"] / 10).to_numpy()
        keys = (data["game"] * 10_000 + data["turn"]).to_numpy()
        return data.with_columns(
            x=pl.Series(x),
            p=pl.Series(self.calibration.probabilities(x, keys)),
            stage=stage_expr(),
        )

    def _annotate_events(self, events: pl.DataFrame) -> pl.DataFrame:
        """Add calibrated probabilities before and after each event.

        After the event that ends the game, the winner's probability is 1
        and everyone else's 0.

        Args:
            events: Event rows of decided games, with `winner_seat`.

        Returns:
            The rows with `p_before_<seat>`, `p_after_<seat>`, `stage`,
            `ends_game`, `actor_delta`, `other_delta` and `moved` (the
            probability that changed hands: half the sum of every seat's
            absolute change).
        """
        events = events.sort("game", "seq")
        last = events.group_by("game").agg(pl.col("seq").max().alias("last_seq"))
        events = events.join(last, on="game").with_columns(
            ends_game=pl.col("seq") == pl.col("last_seq")
        )
        rows = events.height
        columns = {}
        for when in ("before", "after"):
            x = np.stack(
                [
                    (
                        events[f"value_{when}_{s}"] + events[f"vp_{when}_{s}"] / 10
                    ).to_numpy()
                    for s in range(SEATS)
                ],
                axis=1,
            )
            keys = np.repeat(np.arange(rows), SEATS)
            p = self.calibration.probabilities(x.reshape(-1), keys).reshape(rows, SEATS)
            if when == "after":
                ends = events["ends_game"].to_numpy()
                winners = events["winner_seat"].to_numpy()
                p[ends] = 0.0
                p[ends, winners[ends]] = 1.0
            for s in range(SEATS):
                columns[f"p_{when}_{s}"] = p[:, s]
        events = events.with_columns(
            **{k: pl.Series(v) for k, v in columns.items()}, stage=stage_expr()
        )
        seat_delta = [
            pl.when(pl.col("seat") == s).then(
                pl.col(f"p_after_{s}") - pl.col(f"p_before_{s}")
            )
            for s in range(SEATS)
        ]
        other_delta = [
            pl.when(pl.col("other_seat") == s).then(
                pl.col(f"p_after_{s}") - pl.col(f"p_before_{s}")
            )
            for s in range(SEATS)
        ]
        return events.with_columns(
            actor_delta=pl.coalesce(seat_delta),
            other_delta=pl.coalesce(other_delta),
            moved=0.5
            * pl.sum_horizontal(
                (pl.col(f"p_after_{s}") - pl.col(f"p_before_{s}")).abs()
                for s in range(SEATS)
            ),
        )

    # ---------- sections ----------

    def build(self, sample_games: list[int]) -> dict[str, Any]:
        """Compute every dynamics section.

        Args:
            sample_games: Games to include as full replays.

        Returns:
            Section name to JSON-ready values.
        """
        sections = {
            "calibration": self.calibration.report,
            "impact": self.impact(),
            "turning_points": self.turning_points(),
            "resource_values": self.resource_values(),
            "pivots": self.pivots(),
            "comebacks": self.comebacks(),
            "next_moves": self.next_moves(),
        }
        sections["replays"] = self.replays(sample_games)
        return sections

    def impact(self) -> dict[str, Any]:
        """How much each kind of event moves win probability, by stage.

        `moved` is the probability that changed hands; `actor` is the acting
        seat's change; `other` the victim's or trade partner's.

        Returns:
            `by_kind` (kind and stage), and special cases: Largest Army and
            Longest Road captures, settlements and cities by spot pips,
            development cards by the card drawn, robber steals from the
            leader or not, and trades by stage and by what was traded.
        """
        ev = self.events
        return {
            "by_kind": _summary(ev, ["kind", "stage"]),
            "by_kind_all": _summary(ev, ["kind"]),
            "plays": self._chains(ev),
            "captures": self._captures(ev),
            "settlements": _summary(
                ev.filter(pl.col("kind") == "settlement").with_columns(
                    group=pl.when(pl.col("initial"))
                    .then(pl.lit("opening"))
                    .otherwise(pl.lit("later")),
                    pips_bin=(pl.col("pips").clip(0, 15) // 3 * 3),
                ),
                ["group", "pips_bin"],
            ),
            "cities": _summary(
                ev.filter(pl.col("kind") == "city").with_columns(
                    pips_bin=(pl.col("pips").clip(0, 15) // 3 * 3)
                ),
                ["pips_bin"],
            ),
            "dev_draws": _summary(ev.filter(pl.col("kind") == "buy_dev"), ["resource"]),
            "robber": self._robber_targets(ev),
            "trades": self._trade_impact(ev),
        }

    def _captures(self, ev: pl.DataFrame) -> list[dict[str, Any]]:
        """Largest Army and Longest Road changing hands.

        Args:
            ev: Annotated events.

        Returns:
            One row per (award, first claim or steal, stage): the taker's and
            the previous holder's mean change in win probability.
        """
        rows = []
        for award in ("army", "road"):
            took = ev.filter(
                (pl.col(f"{award}_after") == pl.col("seat"))
                & (pl.col(f"{award}_before") != pl.col("seat"))
            )
            loser_delta = pl.coalesce(
                [
                    pl.when(pl.col(f"{award}_before") == s).then(
                        pl.col(f"p_after_{s}") - pl.col(f"p_before_{s}")
                    )
                    for s in range(SEATS)
                ]
            )
            took = took.with_columns(
                how=pl.when(pl.col(f"{award}_before") < 0)
                .then(pl.lit("first claim"))
                .otherwise(pl.lit("steal")),
                loser=loser_delta,
            )
            for row in (
                took.group_by("how", "stage")
                .agg(
                    n=pl.len(),
                    taker=pl.col("actor_delta").mean(),
                    holder=pl.col("loser").mean(),
                    moved=pl.col("moved").mean(),
                )
                .sort("how", "stage")
                .iter_rows(named=True)
            ):
                rows.append({"award": award, **row})
        return rows

    def _chains(self, ev: pl.DataFrame) -> list[dict[str, Any]]:
        """Measure moves that take several events as one.

        A knight is measured through the robber move it causes, Road
        Building through its free roads, and a trade or Year of Plenty
        through the build it pays for when the same player builds next in
        the same turn (otherwise through the trade alone).

        Args:
            ev: Annotated events, sorted by game and sequence.

        Returns:
            One row per move and stage: count and the mover's mean change.
        """
        ev = ev.sort("game", "seq").with_columns(
            next_kind=pl.col("kind").shift(-1).over("game"),
            next_seat=pl.col("seat").shift(-1).over("game"),
            next_turn=pl.col("turn").shift(-1).over("game"),
            next_free=pl.col("free").shift(-1).over("game"),
            **{
                f"next_after_{s}": pl.col(f"p_after_{s}").shift(-1).over("game")
                for s in range(SEATS)
            },
            **{
                f"third_after_{s}": pl.col(f"p_after_{s}").shift(-2).over("game")
                for s in range(SEATS)
            },
        )
        same = (pl.col("next_seat") == pl.col("seat")) & (
            pl.col("next_turn") == pl.col("turn")
        )
        builds = ["settlement", "city", "road", "buy_dev"]
        end_p = {}
        for s in range(SEATS):
            end_p[s] = (
                pl.when(
                    (pl.col("kind") == "knight")
                    & same
                    & (pl.col("next_kind") == "robber")
                )
                .then(pl.col(f"next_after_{s}"))
                .when((pl.col("kind") == "road_building") & same & pl.col("next_free"))
                .then(pl.col(f"third_after_{s}").fill_null(pl.col(f"next_after_{s}")))
                .when(
                    pl.col("kind").is_in(
                        ["bank_trade", "player_trade", "year_of_plenty"]
                    )
                    & same
                    & pl.col("next_kind").is_in(builds)
                )
                .then(pl.col(f"next_after_{s}"))
                .otherwise(pl.col(f"p_after_{s}"))
            )
        chained = ev.filter(
            pl.col("kind").is_in(
                [
                    "knight",
                    "road_building",
                    "bank_trade",
                    "player_trade",
                    "year_of_plenty",
                ]
            )
        ).with_columns(
            move=pl.when(
                pl.col("kind").is_in(["bank_trade", "player_trade", "year_of_plenty"])
                & same
                & pl.col("next_kind").is_in(builds)
            )
            .then(pl.col("kind") + pl.lit(" → ") + pl.col("next_kind"))
            .when(pl.col("kind").is_in(["knight", "road_building"]))
            .then(pl.col("kind") + pl.lit(" (whole play)"))
            .otherwise(pl.col("kind") + pl.lit(" (no build after)")),
            chain_delta=pl.coalesce(
                [
                    pl.when(pl.col("seat") == s).then(
                        end_p[s] - pl.col(f"p_before_{s}")
                    )
                    for s in range(SEATS)
                ]
            ),
        )
        return list(
            chained.group_by("move")
            .agg(
                n=pl.len(),
                actor=pl.col("chain_delta").mean(),
                positive=(pl.col("chain_delta") > 0).mean(),
            )
            .filter(pl.col("n") >= 200)
            .sort("actor", descending=True)
            .iter_rows(named=True)
        )

    def _robber_targets(self, ev: pl.DataFrame) -> list[dict[str, Any]]:
        """Robber moves by whether the victim was the leader.

        Args:
            ev: Annotated events.

        Returns:
            Rows by target (leader, other, nobody) and stage: the mover's
            and the victim's mean change.
        """
        robber = ev.filter(pl.col("kind") == "robber")
        best = pl.max_horizontal(pl.col(f"p_before_{s}") for s in range(SEATS))
        victim_p = pl.coalesce(
            [
                pl.when(pl.col("other_seat") == s).then(pl.col(f"p_before_{s}"))
                for s in range(SEATS)
            ]
        )
        robber = robber.with_columns(
            target=pl.when(pl.col("other_seat") < 0)
            .then(pl.lit("nobody"))
            .when(victim_p >= best)
            .then(pl.lit("leader"))
            .otherwise(pl.lit("other"))
        )
        return [
            row
            for row in robber.group_by("target", "stage")
            .agg(
                n=pl.len(),
                actor=pl.col("actor_delta").mean(),
                victim=pl.col("other_delta").mean(),
            )
            .sort("target", "stage")
            .iter_rows(named=True)
        ]

    def _trade_impact(self, ev: pl.DataFrame) -> dict[str, Any]:
        """Who gains from player trades, by stage and by what changed hands.

        Args:
            ev: Annotated events.

        Returns:
            `by_stage` (proposer and partner mean change) and `pairs` (the
            most and least helpful trades for the proposer, among those seen
            at least 300 times).
        """
        trades = ev.filter(pl.col("kind") == "player_trade")
        by_stage = (
            trades.group_by("stage")
            .agg(
                n=pl.len(),
                proposer=pl.col("actor_delta").mean(),
                partner=pl.col("other_delta").mean(),
            )
            .sort("stage")
        )
        pairs = (
            trades.group_by("give", "get")
            .agg(
                n=pl.len(),
                proposer=pl.col("actor_delta").mean(),
                partner=pl.col("other_delta").mean(),
            )
            .filter(pl.col("n") >= 300)
            .sort("proposer", descending=True)
        )
        return {
            "by_stage": list(by_stage.iter_rows(named=True)),
            "best": list(pairs.head(8).iter_rows(named=True)),
            "worst": list(pairs.tail(8).reverse().iter_rows(named=True)),
        }

    def turning_points(self) -> dict[str, Any]:
        """When games are decided and what flips the lead.

        The decisive moment of a game is the event after which the eventual
        winner's probability stays at or above 50% to the end. A lead
        change is an event after which a different seat has the highest
        probability.

        Returns:
            `decisive` (turn quantiles and the share by stage and by event
            kind and actor), `lead_changes` (per game, and the share caused
            by each kind), and `leader_wins` (how often the leader at a given
            turn goes on to win).
        """
        ev = self.events.with_columns(
            winner_p=pl.coalesce(
                [
                    pl.when(pl.col("winner_seat") == s).then(pl.col(f"p_after_{s}"))
                    for s in range(SEATS)
                ]
            ),
            leader=_argmax_seat("p_after"),
            leader_before=_argmax_seat("p_before"),
        )
        below = (
            ev.filter(pl.col("winner_p") < 0.5)
            .group_by("game")
            .agg(pl.col("seq").max().alias("last_below"))
        )
        decisive = (
            ev.join(below, on="game", how="left")
            .with_columns(pl.col("last_below").fill_null(-1))
            .filter(pl.col("seq") == pl.col("last_below") + 1)
            .with_columns(
                by=pl.when(pl.col("kind") == "roll")
                .then(pl.lit("dice"))
                .when(pl.col("seat") == pl.col("winner_seat"))
                .then(pl.lit("winner's own move"))
                .otherwise(pl.lit("an opponent's move"))
            )
        )
        changes = ev.filter(pl.col("leader") != pl.col("leader_before"))
        games = max(self.games.height, 1)
        turns = decisive["turn"].to_numpy()
        return {
            "decisive": {
                "turn_quantiles": {
                    q: float(np.quantile(turns, q / 100)) for q in (10, 25, 50, 75, 90)
                }
                if len(turns)
                else {},
                "by_stage": _shares(decisive, "stage"),
                "by_kind": _shares(decisive, "kind"),
                "by_who": _shares(decisive, "by"),
                "ending_move": float((decisive["ends_game"]).mean())
                if decisive.height
                else 0.0,
            },
            "lead_changes": {
                "per_game": changes.height / games,
                "by_kind": _shares(changes, "kind"),
                "by_stage": _shares(changes, "stage"),
            },
            "leader_wins": self._leader_wins(),
        }

    def _leader_wins(self) -> list[dict[str, Any]]:
        """How often the seat with the highest probability at a turn wins.

        Returns:
            One row per checkpoint turn: the leader's win rate, its mean
            probability, and how many games were still going.
        """
        rows = []
        for turn in (10, 20, 30, 40, 50, 60, 80):
            at = (
                self.snapshots.filter(pl.col("turn") >= turn)
                .sort("game", "turn")
                .group_by("game", maintain_order=True)
                .agg(pl.col("turn").first().alias("first"))
            )
            snap = self.snapshots.join(at, on="game").filter(
                pl.col("turn") == pl.col("first")
            )
            leaders = snap.sort("p", descending=True).group_by("game").first()
            if leaders.height:
                rows.append(
                    {
                        "turn": turn,
                        "leader_wins": float(leaders["won"].mean()),
                        "leader_p": float(leaders["p"].mean()),
                        "games": leaders.height,
                    }
                )
        return rows

    def resource_values(self) -> dict[str, Any]:
        """What one more card of each resource is worth, and what producing it predicted.

        The network's price is the change in the current player's absolute
        win probability from one more card in hand, at the start of its
        turn. The outcome-based value is, per stage, a logistic regression
        of winning on the cards of each resource produced during that stage,
        converted to probability points per card at a 25% base rate.

        Returns:
            `price_by_stage`, `price_by_scarcity` (price of each resource on
            boards where a given resource is scarcest), `price_by_holding`
            (price when the player already holds none or some of it), and
            `realized_by_stage`.
        """
        current = self.snapshots.filter(pl.col("current")).join(
            self.games.select("game", "scarce_resource"), on="game"
        )
        x = current["x"].to_numpy()
        priced = current.with_columns(
            **{
                f"price_{r}": pl.Series(
                    self.calibration.card_value(x, current[f"shadow_{r}"].to_numpy())
                )
                for r in RESOURCES
            }
        )
        means = [pl.col(f"price_{r}").mean().alias(r) for r in RESOURCES]
        by_stage = (
            priced.group_by("stage").agg(pl.len().alias("n"), *means).sort("stage")
        )
        by_scarcity = (
            priced.group_by("scarce_resource")
            .agg(pl.len().alias("n"), *means)
            .sort("scarce_resource")
        )
        return {
            "price_by_stage": list(by_stage.iter_rows(named=True)),
            "price_by_scarcity": list(by_scarcity.iter_rows(named=True)),
            "price_by_production": self._price_by_production(priced),
            "realized_by_stage": self._realized_values(),
        }

    def _price_by_production(self, priced: pl.DataFrame) -> list[dict[str, Any]]:
        """A resource's price for players who produce none of it so far, and for others.

        Args:
            priced: Current-player snapshots with `price_<resource>`.

        Returns:
            One row per resource and group (`none produced` or `producing`)
            after turn 20.
        """
        late = priced.filter(pl.col("turn") >= 20)
        rows = []
        for r in RESOURCES:
            for label, mask in (
                ("none produced", pl.col(f"produced_{r}") == 0),
                ("producing", pl.col(f"produced_{r}") > 0),
            ):
                group = late.filter(mask)
                if group.height:
                    rows.append(
                        {
                            "resource": r,
                            "group": label,
                            "n": group.height,
                            "price": float(group[f"price_{r}"].mean()),
                        }
                    )
        return rows

    def _realized_values(self) -> list[dict[str, Any]]:
        """Win probability points per card produced in each stage, from outcomes.

        Returns:
            One row per stage with a coefficient per resource.
        """
        snap = self.snapshots.select(
            "game", "seat", "turn", "won", *[f"produced_{r}" for r in RESOURCES]
        )
        rows = []
        for low, high in STAGES[:-1]:
            start = _nearest(snap, low)
            end = _nearest(snap, high)
            window = end.join(start, on=["game", "seat"], suffix="_start")
            counts = np.stack(
                [
                    (window[f"produced_{r}"] - window[f"produced_{r}_start"]).to_numpy()
                    for r in RESOURCES
                ],
                axis=1,
            ).astype(float)
            if len(counts) < 500:
                continue
            coefficients = _logistic(counts, window["won"].cast(pl.Float64).to_numpy())
            rows.append(
                {
                    "stage": stage_label(low),
                    "n": len(counts),
                    **{
                        r: float(c * 0.25 * 0.75)
                        for r, c in zip(RESOURCES, coefficients)
                    },
                }
            )
        return rows

    def pivots(self) -> dict[str, Any]:
        """When players switch to Longest Road or Largest Army, and building against trading.

        A road push is the run of a player's road builds that ends in it
        first taking Longest Road, where no two builds are more than eight
        turns (two rounds) apart. Its start is the pivot. Largest Army is
        dated at the knight that first takes it.

        Returns:
            `road` and `army` (pivot timing, position at the pivot against
            everyone else at the same stage, change in probability over the
            push, and win rate), and `activity` (share of own turns with a
            build, a player trade or a bank trade, by stage, for winners and
            others).
        """
        return {
            "road": self._road_pivot(),
            "army": self._army_pivot(),
            "activity": self._activity(),
        }

    def _road_pivot(self) -> dict[str, Any]:
        """Road pushes that won Longest Road.

        Returns:
            Timing, position and outcome of road pushes; see `pivots`.
        """
        roads = self.events.filter(
            (pl.col("kind") == "road") & ~pl.col("initial")
        ).select(
            "game",
            "seat",
            "turn",
            "road_before",
            "road_after",
            "p_before_0",
            "p_before_1",
            "p_before_2",
            "p_before_3",
            "p_after_0",
            "p_after_1",
            "p_after_2",
            "p_after_3",
        )
        rows = []
        for (game, seat), group in roads.group_by("game", "seat"):
            group = group.sort("turn")
            turns = group["turn"].to_list()
            took = [
                i
                for i, (b, a) in enumerate(
                    zip(group["road_before"], group["road_after"])
                )
                if a == seat and b != seat
            ]
            if not took:
                continue
            end = took[0]
            start = end
            while start > 0 and turns[start] - turns[start - 1] <= 8:
                start -= 1
            rows.append(
                {
                    "game": game,
                    "seat": seat,
                    "pivot_turn": turns[start],
                    "claim_turn": turns[end],
                    "roads": end - start + 1,
                    "p_start": group[f"p_before_{seat}"][start],
                    "p_claim": group[f"p_after_{seat}"][end],
                }
            )
        return self._pivot_summary(pl.DataFrame(rows), "pivot_turn")

    def _army_pivot(self) -> dict[str, Any]:
        """Knights that first took Largest Army, against the position 12 turns before.

        Returns:
            Timing, position and outcome; see `pivots`.
        """
        took = (
            self.events.filter(
                (pl.col("kind") == "knight")
                & (pl.col("army_after") == pl.col("seat"))
                & (pl.col("army_before") != pl.col("seat"))
            )
            .sort("seq")
            .group_by("game", "seat")
            .first()
        )
        rows = [
            {
                "game": r["game"],
                "seat": r["seat"],
                "pivot_turn": max(0, r["turn"] - 12),
                "claim_turn": r["turn"],
                "p_claim": r[f"p_after_{r['seat']}"],
            }
            for r in took.iter_rows(named=True)
        ]
        frame = pl.DataFrame(rows)
        if frame.height:
            start = self.snapshots.select("game", "seat", "turn", "p")
            frame = (
                frame.join(start, on=["game", "seat"])
                .filter(pl.col("turn") <= pl.col("pivot_turn") + 3)
                .sort("turn")
                .group_by("game", "seat")
                .last()
                .rename({"p": "p_start"})
                .drop("turn")
            )
        return self._pivot_summary(frame, "pivot_turn")

    def _pivot_summary(self, pushes: pl.DataFrame, turn_column: str) -> dict[str, Any]:
        """Describe pivots: when, from what position, and how they ended.

        The position at the pivot is compared with every other player's
        snapshot in the same 10-turn window who did not pivot then.

        Args:
            pushes: One row per pivot with `game`, `seat`, `pivot_turn`,
                `claim_turn`, `p_start` and `p_claim`.
            turn_column: The column holding the pivot turn.

        Returns:
            Counts, timing, probability before and after, win rate, and the
            position at the pivot against the comparison group.
        """
        if pushes.height == 0:
            return {"n": 0}
        outcomes = self.players.select("game", "seat", "won")
        pushes = pushes.join(outcomes, on=["game", "seat"])
        position = self._position_at(pushes, turn_column)
        return {
            "n": pushes.height,
            "per_game": pushes.height / max(self.games.height, 1),
            "pivot_turn": _quantiles(pushes[turn_column]),
            "claim_turn": _quantiles(pushes["claim_turn"]),
            "p_start": float(pushes["p_start"].mean()),
            "p_claim": float(pushes["p_claim"].mean()),
            "win_rate": float(pushes["won"].mean()),
            "winners_share": float(
                pushes.filter(pl.col("won")).height / max(self.games.height, 1)
            ),
            "position": position,
        }

    def _position_at(
        self, pushes: pl.DataFrame, turn_column: str
    ) -> list[dict[str, Any]]:
        """Compare players' positions at their pivot with everyone else's.

        Args:
            pushes: Pivots with `game`, `seat` and the pivot turn.
            turn_column: The column holding the pivot turn.

        Returns:
            One row per feature: mean for pivoting players and for others at
            the same stage.
        """
        snap = self.snapshots.with_columns(
            wood_brick=(pl.col("produced_WOOD") + pl.col("produced_BRICK"))
            / pl.max_horizontal(
                pl.sum_horizontal(pl.col(f"produced_{r}") for r in RESOURCES), 1
            ),
            ore_wheat=(pl.col("produced_ORE") + pl.col("produced_WHEAT"))
            / pl.max_horizontal(
                pl.sum_horizontal(pl.col(f"produced_{r}") for r in RESOURCES), 1
            ),
            window=pl.col("turn") // 10,
        )
        at = (
            pushes.select("game", "seat", pl.col(turn_column).alias("pivot"))
            .join(snap, on=["game", "seat"])
            .filter(pl.col("turn") <= pl.col("pivot"))
            .sort("turn")
            .group_by("game", "seat")
            .last()
        )
        windows = at.select("window").unique()
        pivoting = at.select("game", "seat").with_columns(pl.lit(True).alias("pivoted"))
        others = snap.join(windows, on="window").join(
            pivoting, on=["game", "seat"], how="anti"
        )
        features = {
            "p": "Win probability",
            "vp": "Victory points",
            "settlements": "Settlements",
            "cities": "Cities",
            "roads": "Roads",
            "road_length": "Longest road length",
            "knights": "Knights played",
            "dev_hand": "Unplayed dev cards",
            "hand": "Cards in hand",
            "wood_brick": "Share of production: wood + brick",
            "ore_wheat": "Share of production: ore + wheat",
        }
        return [
            {
                "feature": label,
                "pivoting": float(at[column].cast(pl.Float64).mean()),
                "others": float(others[column].cast(pl.Float64).mean()),
            }
            for column, label in features.items()
        ]

    def _activity(self) -> list[dict[str, Any]]:
        """Share of own turns with a build, a player trade or a bank trade.

        Returns:
            One row per stage and outcome (winners, others).
        """
        kinds = {
            "build": ["settlement", "city", "buy_dev"],
            "road": ["road"],
            "player_trade": ["player_trade"],
            "bank_trade": ["bank_trade"],
        }
        turns = self.snapshots.filter(pl.col("current")).select(
            "game", "turn", "seat", "won", "stage"
        )
        flags = (
            self.events.filter(~pl.col("initial") & ~pl.col("free"))
            .group_by("game", "turn", "seat")
            .agg(
                **{
                    name: pl.col("kind").is_in(members).any()
                    for name, members in kinds.items()
                }
            )
        )
        joined = turns.join(
            flags, on=["game", "turn", "seat"], how="left"
        ).with_columns(pl.col(name).fill_null(False) for name in kinds)
        return list(
            joined.group_by("stage", "won")
            .agg(pl.len().alias("turns"), *[pl.col(name).mean() for name in kinds])
            .sort("stage", "won")
            .iter_rows(named=True)
        )

    def comebacks(self) -> dict[str, Any]:
        """How winners got there: from the front, overtaking, or from far behind.

        Each winner is labelled by its probability path: `led from the
        setup` if it had the highest probability at the first turn and never
        fell below 15%, `comeback` if it fell to 15% or less at or after
        turn 20, and `overtook` otherwise. For every winner, each event's
        change in its probability is credited to its own moves (by kind),
        to dice, or to opponents' moves.

        Returns:
            Label shares overall and by seat, the upset rate (how often the
            player with the highest probability after the setup loses), and
            where each label's gains came from.
        """
        snap = self.snapshots.filter(pl.col("won"))
        first = (
            snap.sort("turn")
            .group_by("game")
            .first()
            .select("game", pl.col("p").alias("p_setup"))
        )
        leaders = (
            self.snapshots.sort("turn")
            .group_by("game", "seat")
            .first()
            .sort("p", descending=True)
            .group_by("game")
            .first()
            .select(
                "game",
                pl.col("seat").alias("setup_leader"),
                pl.col("won").alias("leader_won"),
            )
        )
        lows = (
            snap.filter(pl.col("turn") >= 20)
            .group_by("game")
            .agg(pl.col("p").min().alias("p_low"))
        )
        lowest = snap.group_by("game").agg(pl.col("p").min().alias("p_min"))
        winners = (
            self.games.select("game", "winner_seat")
            .join(first, on="game")
            .join(leaders, on="game")
            .join(lows, on="game", how="left")
            .join(lowest, on="game")
            .with_columns(
                path=pl.when(pl.col("p_low").fill_null(1.0) <= 0.15)
                .then(pl.lit("comeback"))
                .when(
                    (pl.col("setup_leader") == pl.col("winner_seat"))
                    & (pl.col("p_min") > 0.15)
                )
                .then(pl.lit("led from the setup"))
                .otherwise(pl.lit("overtook"))
            )
        )
        return {
            "paths": _shares(winners, "path"),
            "paths_by_seat": [
                {
                    "seat": seat + 1,
                    "paths": _shares(group, "path"),
                    "wins": group.height,
                }
                for (seat,), group in sorted(
                    winners.group_by("winner_seat"), key=lambda kv: kv[0]
                )
            ],
            "upset_rate": float(1 - winners["leader_won"].mean()),
            "setup_leader_wins": float(winners["leader_won"].mean()),
            "sources": self._gain_sources(winners),
        }

    def _gain_sources(self, winners: pl.DataFrame) -> list[dict[str, Any]]:
        """Where each kind of winner's probability gains came from.

        Args:
            winners: One row per decided game with `winner_seat`, `path`.

        Returns:
            One row per path and source: mean summed change per game.
        """
        ev = self.events.join(winners.select("game", "path"), on="game").with_columns(
            winner_delta=pl.coalesce(
                [
                    pl.when(pl.col("winner_seat") == s).then(
                        pl.col(f"p_after_{s}") - pl.col(f"p_before_{s}")
                    )
                    for s in range(SEATS)
                ]
            ),
            source=pl.when(pl.col("kind") == "roll")
            .then(pl.lit("dice"))
            .when(pl.col("seat") != pl.col("winner_seat"))
            .then(pl.lit("opponents' moves"))
            .otherwise(pl.col("kind")),
        )
        per_game = ev.group_by("path", "game", "source").agg(
            pl.col("winner_delta").sum().alias("gain")
        )
        games = winners.group_by("path").len().rename({"len": "games"})
        return list(
            per_game.group_by("path", "source")
            .agg(pl.col("gain").sum().alias("total"))
            .join(games, on="path")
            .with_columns(gain=pl.col("total") / pl.col("games"))
            .select("path", "source", "gain", "games")
            .sort("path", "gain", descending=[False, True])
            .iter_rows(named=True)
        )

    def next_moves(self) -> list[dict[str, Any]]:
        """In a position of a given stage, score and chance, which next build helped.

        Positions are the current player's turn starts, binned by stage,
        victory points (2-3, 4-5, 6-7, 8-9) and win probability (fifths).
        The next build is that player's next settlement, city, paid road or
        development card. Outcomes are the eventual win rate and the change
        in probability over the next eight turns.

        Returns:
            One row per bin and next build with at least 150 cases.
        """
        snap = self.snapshots.select(
            "game", "seat", "turn", "p", "vp", "won", "stage", "current"
        )
        builds = self.events.filter(
            pl.col("kind").is_in(["settlement", "city", "road", "buy_dev"])
            & ~pl.col("initial")
            & ~pl.col("free")
        ).select(
            "game", "seat", pl.col("turn").alias("build_turn"), pl.col("seq"), "kind"
        )
        current = snap.filter(pl.col("current"))
        nxt = (
            current.join(builds, on=["game", "seat"])
            .filter(pl.col("build_turn") >= pl.col("turn"))
            .sort("seq")
            .group_by("game", "seat", "turn")
            .first()
        )
        later = snap.select(
            "game",
            "seat",
            pl.col("turn").alias("later_turn"),
            pl.col("p").alias("p_later"),
        )
        nxt = (
            nxt.with_columns(target=pl.col("turn") + 8)
            .join(later, on=["game", "seat"])
            .filter(pl.col("later_turn") >= pl.col("target"))
            .sort("later_turn")
            .group_by("game", "seat", "turn")
            .first()
            .with_columns(
                vp_bin=(pl.col("vp").clip(2, 9) // 2 * 2),
                p_bin=(pl.col("p") * 5).floor().clip(0, 4).cast(pl.Int32),
                gain=pl.col("p_later") - pl.col("p"),
            )
        )
        totals = nxt.group_by("stage", "vp_bin", "p_bin").len().rename({"len": "bin_n"})
        return list(
            nxt.group_by("stage", "vp_bin", "p_bin", "kind")
            .agg(
                n=pl.len(),
                win=pl.col("won").mean(),
                gain=pl.col("gain").mean(),
            )
            .join(totals, on=["stage", "vp_bin", "p_bin"])
            .with_columns(share=pl.col("n") / pl.col("bin_n"))
            .filter(pl.col("n") >= 150)
            .sort("stage", "vp_bin", "p_bin", "kind")
            .iter_rows(named=True)
        )

    def replays(self, games: list[int]) -> list[dict[str, Any]]:
        """Full timelines of a few games, for the replay view.

        Args:
            games: Game ids to include.

        Returns:
            One entry per game: per-turn probabilities by seat, every event
            (compact), the eight biggest swings, and the decisive event.
        """
        out = []
        for game in games:
            ev = self.events.filter(pl.col("game") == game).sort("seq")
            if ev.height == 0:
                continue
            snap = self.snapshots.filter(pl.col("game") == game).sort("turn", "seat")
            turns = snap["turn"].unique().sort().to_list()
            curve = [
                [
                    round(float(v), 4)
                    for v in snap.filter(pl.col("turn") == t).sort("seat")["p"]
                ]
                for t in turns
            ]
            events = [
                {
                    "seq": r["seq"],
                    "turn": r["turn"],
                    "seat": r["seat"],
                    "kind": r["kind"],
                    "initial": r["initial"],
                    "node": r["node"],
                    "edge": r["edge"],
                    "tile": r["tile"],
                    "dice": r["dice"],
                    "resource": r["resource"],
                    "other": r["other_seat"],
                    "give": r["give"],
                    "get": r["get"],
                    "road": r["road_after"],
                    "army": r["army_after"],
                    "p": [round(r[f"p_after_{s}"], 3) for s in range(SEATS)],
                    "delta": round(r["actor_delta"], 3),
                    "moved": round(r["moved"], 3),
                    "vp": [r[f"vp_after_{s}"] for s in range(SEATS)],
                }
                for r in ev.iter_rows(named=True)
            ]
            events = [_compact(e) for e in events]
            winner = ev["winner_seat"][0]
            below = [e["seq"] for e in events if e["p"][winner] < 0.5]
            decisive = below[-1] + 1 if below else 0
            swings = sorted(
                (e for e in events if not e.get("initial")), key=lambda e: -e["moved"]
            )[:8]
            out.append(
                {
                    "game": game,
                    "turns": turns,
                    "curve": curve,
                    "events": events,
                    "swings": sorted(e["seq"] for e in swings),
                    "decisive": decisive,
                    "winner": winner,
                }
            )
        return out


def _summary(ev: pl.DataFrame, keys: list[str]) -> list[dict[str, Any]]:
    """Mean changes in win probability per group of events.

    Args:
        ev: Annotated events with `moved`.
        keys: Columns to group by.

    Returns:
        One row per group: `n`, `actor` (mean change for the actor),
        `positive` (share where the actor gained), `moved` and `other`.
    """
    return list(
        ev.group_by(keys)
        .agg(
            n=pl.len(),
            actor=pl.col("actor_delta").mean(),
            positive=(pl.col("actor_delta") > 0).mean(),
            moved=pl.col("moved").mean(),
            other=pl.col("other_delta").mean(),
        )
        .sort(keys)
        .iter_rows(named=True)
    )


def _shares(frame: pl.DataFrame, key: str) -> list[dict[str, Any]]:
    """Share of rows in each group.

    Args:
        frame: Rows.
        key: Column to group by.

    Returns:
        One row per group with `group`, `n` and `share`, largest first.
    """
    if frame.height == 0:
        return []
    counts = frame.group_by(key).len().sort("len", descending=True)
    return [
        {"group": g, "n": n, "share": n / frame.height} for g, n in counts.iter_rows()
    ]


def _argmax_seat(prefix: str) -> pl.Expr:
    """The seat with the highest probability among `<prefix>_<seat>` columns.

    Args:
        prefix: `p_before` or `p_after`.

    Returns:
        An integer expression; ties go to the lower seat.
    """
    best = pl.max_horizontal(pl.col(f"{prefix}_{s}") for s in range(SEATS))
    expression = pl.lit(SEATS - 1)
    for s in reversed(range(SEATS - 1)):
        expression = (
            pl.when(pl.col(f"{prefix}_{s}") >= best)
            .then(pl.lit(s))
            .otherwise(expression)
        )
    return expression


def _nearest(snap: pl.DataFrame, turn: int) -> pl.DataFrame:
    """Each player's snapshot at the first turn at or after `turn`.

    Players whose game ended before `turn` take their last snapshot.

    Args:
        snap: Snapshot rows.
        turn: Target turn.

    Returns:
        One row per game and seat.
    """
    after = (
        snap.filter(pl.col("turn") >= turn)
        .sort("turn")
        .group_by("game", "seat")
        .first()
    )
    last = snap.sort("turn").group_by("game", "seat").last()
    missing = last.join(after.select("game", "seat"), on=["game", "seat"], how="anti")
    return pl.concat([after, missing])


def _logistic(
    features: np.ndarray, outcome: np.ndarray, steps: int = 400
) -> np.ndarray:
    """Fit a logistic regression with an intercept by Newton's method.

    Args:
        features: One row per sample.
        outcome: 0 or 1 per sample.
        steps: Newton iterations at most.

    Returns:
        The coefficients of the features (intercept dropped).
    """
    X = np.column_stack([np.ones(len(features)), features])
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w)))
        gradient = X.T @ (outcome - p)
        hessian = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(X.shape[1])
        update = np.linalg.solve(hessian, gradient)
        w += update
        if np.abs(update).max() < 1e-8:
            break
    return w[1:]


def _quantiles(values: pl.Series) -> dict[str, float]:
    """Quartiles and median of a column.

    Args:
        values: Numbers.

    Returns:
        `p25`, `p50` and `p75`.
    """
    array = values.to_numpy()
    return {f"p{q}": float(np.quantile(array, q / 100)) for q in (25, 50, 75)}


def _compact(event: dict[str, Any]) -> dict[str, Any]:
    """Drop an event's fields that hold their "not applicable" value.

    Args:
        event: A replay event.

    Returns:
        The event without fields equal to -1, `""` or `False`; the
        dashboard treats missing fields as those defaults.
    """
    keep = {"seq", "turn", "seat", "kind", "p", "delta", "moved", "vp"}
    return {k: v for k, v in event.items() if k in keep or not _is_default(v)}


def _is_default(value: Any) -> bool:
    """Whether a replay field holds its "not applicable" value.

    Compares by type, since `0 == False` in Python and seat or node 0 is a
    real value.

    Args:
        value: A field value.

    Returns:
        True for -1, `""`, `False` and `None`.
    """
    if value is None or value is False or value == "":
        return True
    return type(value) is int and value == -1


def _row(rows: list[dict[str, Any]], **match: Any) -> dict[str, Any] | None:
    """The first row whose fields equal the given values.

    Args:
        rows: Rows to search.
        **match: Field values to match.

    Returns:
        The row, or `None`.
    """
    return next((r for r in rows if all(r.get(k) == v for k, v in match.items())), None)


def _size(value: float) -> str:
    """Format the size of a probability change in percentage points, unsigned.

    Args:
        value: A change in probability.

    Returns:
        Such as `"7.4 pts"`.
    """
    return f"{abs(100 * value):.1f} pts"


def _pts(value: float) -> str:
    """Format a probability change in percentage points, signed.

    Args:
        value: A change in probability.

    Returns:
        Such as `"+7.4 pts"`.
    """
    return f"{'+' if value >= 0 else '−'}{abs(100 * value):.1f} pts"


def dynamics_takeaways(d: dict[str, Any]) -> list[dict[str, str]]:
    """Write the dynamics findings as short sentences, each tied to a view.

    Every number comes from the sections; a finding is skipped when the
    numbers it needs are missing.

    Args:
        d: The sections from `DynamicsBuilder.build`.

    Returns:
        Findings with `view` (the dashboard panel that explains them),
        `headline` and `detail`.
    """
    found: list[dict[str, str] | None] = [
        _whatif_takeaway(d.get("whatif")),
        _decided_takeaway(d["turning_points"]),
        _comeback_takeaway(d["comebacks"]),
        _road_takeaway(d["impact"]["captures"], d["pivots"]["road"]),
        _army_takeaway(d["impact"]["captures"]),
        _value_takeaway(d["resource_values"]),
        _trade_takeaway(d["impact"]["plays"]),
        _activity_takeaway(d["pivots"]["activity"]),
        _robber_takeaway(d["impact"]["robber"]),
    ]
    return [f for f in found if f is not None]


def _whatif_takeaway(w: dict[str, Any] | None) -> dict[str, str] | None:
    """How good the bot's own moves were at key moments, by playouts.

    Args:
        w: The what-if summary, or `None` when no playouts were run.

    Returns:
        The finding, or `None` if there are no playouts.
    """
    if not w or not w.get("positions"):
        return None
    reasons = {r["reason"]: r for r in w["by_reason"]}
    opening = reasons.get("opening")
    later = [r for k, r in reasons.items() if k != "opening"]
    later_n = sum(r["n"] for r in later)
    later_rate = sum(r["clearly_better"] * r["n"] for r in later) / max(later_n, 1)
    if opening is None:
        return None
    return {
        "view": "whatif",
        "headline": "The bot's weak spot is its opening",
        "detail": (
            f"Each move the bot considered at {w['positions']} key moments was played "
            f"out {w['playouts']} times from the identical position. A clearly better "
            f"first settlement existed in {100 * opening['clearly_better']:.0f}% of "
            f"openings; later, at the biggest swings and decisive moments, in only "
            f"{100 * later_rate:.0f}%. When a better move existed it was worth "
            f"{_pts(w['gain_when_clear'])} on average."
        ),
    }


def _decided_takeaway(tp: dict[str, Any]) -> dict[str, str] | None:
    """When and how games are decided.

    Args:
        tp: The section values it is computed from.
        Any]: The section values it is computed from.

    Returns:
        The finding, or `None` if its numbers are missing.
    """
    q = tp["decisive"].get("turn_quantiles")
    who = {r["group"]: r["share"] for r in tp["decisive"]["by_who"]}
    if not q or not who:
        return None
    return {
        "view": "decisive",
        "headline": f"Games are decided around turn {q[50]:.0f}",
        "detail": (
            f"Half of all games are settled for good (the winner never again drops "
            f"below 50%) only after turn {q[50]:.0f}. The deciding event was the "
            f"winner's own move in {100 * who.get("winner's own move", 0):.0f}% of games, "
            f"a dice roll in {100 * who.get('dice', 0):.0f}%, and an opponent's move in "
            f"{100 * who.get("an opponent's move", 0):.0f}%."
        ),
    }


def _comeback_takeaway(cb: dict[str, Any]) -> dict[str, str] | None:
    """How often favourites lose and how comebacks are built.

    Args:
        cb: The section values it is computed from.
        Any]: The section values it is computed from.

    Returns:
        The finding, or `None` if its numbers are missing.
    """
    paths = {r["group"]: r["share"] for r in cb["paths"]}
    sources = cb["sources"]
    dice_back = _row(sources, path="comeback", source="dice")
    dice_front = _row(sources, path="led from the setup", source="dice")
    builds_back = sum(
        r["gain"]
        for r in sources
        if r["path"] == "comeback" and r["source"] in ("settlement", "city")
    )
    if not paths or dice_back is None or dice_front is None:
        return None
    return {
        "view": "comebacks",
        "headline": f"{100 * paths.get('comeback', 0):.0f}% of wins are comebacks",
        "detail": (
            f"The favourite after the setup loses {100 * cb['upset_rate']:.0f}% of the time. "
            f"{100 * paths.get('comeback', 0):.0f}% of winners were at 15% or less after turn 20. "
            f"Comebacks are built, not rolled: dice gave them {_pts(dice_back['gain'])} over a "
            f"game against {_pts(dice_front['gain'])} for front-runners, and settlements and "
            f"cities gave them {_pts(builds_back)}."
        ),
    }


def _road_takeaway(captures: list[dict], road: dict[str, Any]) -> dict[str, str] | None:
    """Longest Road is worth little early and a lot late.

    Args:
        captures: The section values it is computed from.
        road: The section values it is computed from.
        Any]: The section values it is computed from.

    Returns:
        The finding, or `None` if its numbers are missing.
    """
    early = _row(captures, award="road", how="first claim", stage="20-39")
    late = _row(captures, award="road", how="steal", stage="80+") or _row(
        captures, award="road", how="steal", stage="60-79"
    )
    if early is None or late is None or not road.get("n"):
        return None
    pos = {r["feature"]: r for r in road["position"]}
    wb = pos.get("Share of production: wood + brick")
    return {
        "view": "road",
        "headline": "Longest Road is a late-game weapon",
        "detail": (
            f"Claiming it in turns 20-39 is worth {_pts(early['taker'])}; stealing it after "
            f"turn {late['stage'].split('-')[0].rstrip('+')} swings {_pts(late['taker'])} to the taker "
            f"and {_pts(late['holder'])} to the holder. Road pushes start around turn "
            f"{road['pivot_turn']['p50']:.0f}, from wood-and-brick economies "
            f"({100 * wb['pivoting']:.0f}% of production vs {100 * wb['others']:.0f}%)."
            if wb
            else ""
        ),
    }


def _army_takeaway(captures: list[dict]) -> dict[str, str] | None:
    """Largest Army swings.

    Args:
        captures: The section values it is computed from.

    Returns:
        The finding, or `None` if its numbers are missing.
    """
    early = _row(captures, award="army", how="first claim", stage="20-39")
    late = _row(captures, award="army", how="steal", stage="80+") or _row(
        captures, award="army", how="steal", stage="60-79"
    )
    if early is None or late is None:
        return None
    return {
        "view": "army",
        "headline": "Largest Army matters when it changes hands late",
        "detail": (
            f"A first claim in turns 20-39 is worth only {_pts(early['taker'])}. Taking it "
            f"from someone after turn {late['stage'].split('-')[0].rstrip('+')} is worth "
            f"{_pts(late['taker'])}, and costs the holder {_size(late['holder'])}."
        ),
    }


def _value_takeaway(rv: dict[str, Any]) -> dict[str, str] | None:
    """Which resource pays off more than the network prices it, by stage.

    Args:
        rv: The section values it is computed from.
        Any]: The section values it is computed from.

    Returns:
        The finding, or `None` if its numbers are missing.
    """
    price = {r["stage"]: r for r in rv["price_by_stage"]}
    realized = {r["stage"]: r for r in rv["realized_by_stage"]}
    best = None
    for stage in ("20-39", "40-59"):
        if stage in price and stage in realized:
            for r in RESOURCES:
                ratio = realized[stage][r] / max(price[stage][r], 1e-9)
                if best is None or ratio > best[0]:
                    best = (ratio, stage, r)
    early = price.get("0-19")
    if best is None or early is None:
        return None
    ratio, stage, resource = best
    top = max(RESOURCES, key=lambda r: early[r])
    return {
        "view": "values",
        "headline": f"{resource.title()} pays off more than it is priced",
        "detail": (
            f"The bot prices {top.lower()} highest early ({_pts(early[top])} per card in "
            f"turns 0-19). But in turns {stage}, each {resource.lower()} produced predicted "
            f"{ratio:.1f}× more win probability than the bot's own price for it."
        ),
    }


def _trade_takeaway(plays: list[dict]) -> dict[str, str] | None:
    """Trades are worth what they build.

    Args:
        plays: The section values it is computed from.

    Returns:
        The finding, or `None` if its numbers are missing.
    """
    settle = _row(plays, move="player_trade → settlement")
    road = _row(plays, move="bank_trade → road")
    idle = _row(plays, move="bank_trade (no build after)")
    if settle is None or road is None or idle is None:
        return None
    return {
        "view": "plays",
        "headline": "A trade is worth what it builds",
        "detail": (
            f"Trading with a player to finish a settlement gains {_pts(settle['actor'])}. "
            f"A 4:1 bank trade into a road changes the trader's chances by "
            f"{_pts(road['actor'])}, and a bank trade with no build that turn by "
            f"{_pts(idle['actor'])}."
        ),
    }


def _activity_takeaway(activity: list[dict]) -> dict[str, str] | None:
    """Winners build on more of their turns.

    Args:
        activity: The section values it is computed from.

    Returns:
        The finding, or `None` if its numbers are missing.
    """
    mid_w = _row(activity, stage="40-59", won=True)
    mid_o = _row(activity, stage="40-59", won=False)
    late_w = _row(activity, stage="80+", won=True) or _row(
        activity, stage="60-79", won=True
    )
    late_o = _row(activity, stage=late_w["stage"], won=False) if late_w else None
    if not (mid_w and mid_o and late_w and late_o):
        return None
    return {
        "view": "activity",
        "headline": "Winners convert, they don't hoard",
        "detail": (
            f"In turns 40-59 winners build on {100 * mid_w['build']:.0f}% of their turns, others "
            f"on {100 * mid_o['build']:.0f}%. Late, winners lean on the bank: a bank trade on "
            f"{100 * late_w['bank_trade']:.0f}% of turns vs {100 * late_o['bank_trade']:.0f}%."
        ),
    }


def _robber_takeaway(rows: list[dict]) -> dict[str, str] | None:
    """Who the robber should hit.

    Args:
        rows: The section values it is computed from.

    Returns:
        The finding, or `None` if its numbers are missing.
    """
    leader = _row(rows, target="leader", stage="60-79")
    other = _row(rows, target="other", stage="60-79")
    if leader is None or other is None:
        return None
    return {
        "view": "robber",
        "headline": "Late, rob the leader",
        "detail": (
            f"After turn 60 a steal from the leader costs them {_size(leader['victim'])}, a "
            f"steal from anyone else {_size(other['victim'])}; the robber gains "
            f"{_size(leader['actor'])} and {_size(other['actor'])}."
        ),
    }
