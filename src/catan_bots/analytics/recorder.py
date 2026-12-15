"""Record what happens in one game: openings, production, spending, trades and dice.

`GameRecorder` plays a game through `CatanAECEnv` with one agent per seat and
watches every step. Each step runs at most one catanatron action, and the
only hand changes without an engine action are domestic trades, so every
change in a player's hand can be attributed to its cause: production,
starting resources, building, a bank or port trade, a player trade, the
robber, a discard or a development card.

The result is flat rows (plain dicts) ready for a data frame: one per game,
one per player, one per completed player trade, one per bank trade and one
per robber move.
"""

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from catanatron import Color
from catanatron.models.enums import ActionType
from catanatron.models.map import PORT_DIRECTION_TO_NODEREFS, CatanMap
from catanatron.state import State
from catanatron.state_functions import player_key

from catan_bots.envs import CatanAECEnv

RESOURCES = ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")
DICE_SUMS = tuple(range(2, 13))
PIPS = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}
BUILD_KINDS = ("road", "free_road", "settlement", "city", "dev_card", "bank_trade")
DEV_CARDS = ("KNIGHT", "YEAR_OF_PLENTY", "MONOPOLY", "ROAD_BUILDING", "VICTORY_POINT")
FLOWS = (
    "produced",
    "starting",
    "bank_given",
    "bank_got",
    "player_given",
    "player_got",
    "stolen",
    "robbed",
    "discarded",
    "monopoly_got",
    "monopoly_lost",
    "plenty_got",
)
"""Resource flows tracked per player and resource, named for the column prefix."""


class SeatAgent(Protocol):
    """Anything that can choose an action for a seat (see `training.agents`)."""

    def act(self, env: CatanAECEnv, agent: str, observation: dict) -> int:
        """Choose an action index for `agent`."""


class GameWatcher(Protocol):
    """Extra recording that sees every step of a game (see `timeline`)."""

    def start(self, env: CatanAECEnv, game_id: int) -> None:
        """Prepare for a new game, just after the environment is reset."""

    def after_step(self, env: CatanAECEnv, step: "StepResult") -> None:
        """Look at the game just after one step."""

    def finish(self, env: CatanAECEnv) -> dict[str, list[dict[str, Any]]]:
        """Return the game's extra tables, by table name."""


@dataclass
class PlayerTally:
    """Running totals for one player during a game.

    Attributes:
        flows: Cards moved per flow name and resource.
        openings: Node ids of the opening settlements, in order.
        builds: Count per build kind after the opening.
        first_turn: Turn of the first build of each kind after the opening.
        dev_played: Development cards played, by type.
    """

    flows: dict[str, Counter] = field(
        default_factory=lambda: {name: Counter() for name in FLOWS}
    )
    openings: list[int] = field(default_factory=list)
    builds: Counter = field(default_factory=Counter)
    first_turn: dict[str, int] = field(default_factory=dict)
    dev_played: Counter = field(default_factory=Counter)

    def built(self, kind: str, turn: int) -> None:
        """Count one build and remember the turn of the first.

        Args:
            kind: `"road"`, `"free_road"` (from Road Building),
                `"settlement"`, `"city"`, `"dev_card"` or `"bank_trade"`.
            turn: The turn it happened in.
        """
        self.builds[kind] += 1
        self.first_turn.setdefault(kind, turn)


@dataclass
class GameRecord:
    """Everything recorded about one game, as flat rows.

    Attributes:
        game: One row of game-level facts.
        players: One row per seat.
        trades: One row per completed player-to-player trade.
        bank_trades: One row per trade with the bank or a port.
        robber_moves: One row per robber move.
        extra: Tables added by watchers, by table name.
    """

    game: dict[str, Any]
    players: list[dict[str, Any]]
    trades: list[dict[str, Any]]
    bank_trades: list[dict[str, Any]]
    robber_moves: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def tables(self) -> dict[str, list[dict[str, Any]]]:
        """Every table's rows, by table name.

        Returns:
            The fixed tables (`games` as one row) and the watchers' tables.
        """
        return {
            "games": [self.game],
            "players": self.players,
            "trades": self.trades,
            "bank_trades": self.bank_trades,
            "robber_moves": self.robber_moves,
            **self.extra,
        }


class GameRecorder:
    """Play games through the environment and record them.

    Attributes:
        env: The environment games are played in.
        watchers: Extra recorders that see every step and add tables.
        robber_cause: What last triggered the robber in the current game:
            `"seven"` or `"knight"`.
    """

    def __init__(
        self, env: CatanAECEnv, watchers: tuple[GameWatcher, ...] = ()
    ) -> None:
        """Bind the recorder to an environment.

        Args:
            env: The environment; it is reset for every game.
            watchers: Extra recorders, such as `timeline.TimelineWatcher`.
        """
        self.env = env
        self.watchers = watchers
        self.robber_cause = "seven"

    def play(
        self,
        agents: dict[str, SeatAgent],
        labels: dict[str, str],
        seed: int,
        game_id: int,
    ) -> GameRecord:
        """Play one game to the end and record it.

        Args:
            agents: The agent playing each seat, by agent name.
            labels: A name for each seat's agent (such as the policy file),
                stored with the player rows.
            seed: Game seed.
            game_id: Identifier stored in every row.

        Returns:
            The game's record.
        """
        env = self.env
        env.reset(seed=seed)
        self.robber_cause = "seven"
        state = env.game.state
        tallies = {color: PlayerTally() for color in state.colors}
        rolls: Counter = Counter()
        trades: list[dict[str, Any]] = []
        bank: list[dict[str, Any]] = []
        robber: list[dict[str, Any]] = []
        board = describe_board(state.board.map, state.board.robber_coordinate)
        for watcher in self.watchers:
            watcher.start(env, game_id)
        for agent in env.agent_iter():
            observation, _, terminated, truncated, _ = env.last()
            if terminated or truncated:
                env.step(None)
                continue
            before = _Step.capture(env)
            env.step(agents[agent].act(env, agent, observation))
            step = before.finish(env)
            self._attribute(step, tallies, rolls, trades, bank, game_id)
            if step.action is not None:
                self._track_robber(step, robber, game_id)
            for watcher in self.watchers:
                watcher.after_step(env, step)
        record = self._record(
            game_id, seed, board, tallies, rolls, trades, bank, labels
        )
        record.robber_moves = robber
        for watcher in self.watchers:
            record.extra.update(watcher.finish(env))
        return record

    def _track_robber(
        self, step: "StepResult", moves: list[dict[str, Any]], game_id: int
    ) -> None:
        """Remember what triggered the robber, and record each robber move.

        Args:
            step: What the step did; its action is not `None`.
            moves: Robber moves so far, appended to.
            game_id: The game's identifier.
        """
        kind = step.action.action_type
        if kind is ActionType.ROLL:
            self.robber_cause = "seven"
        elif kind is ActionType.PLAY_KNIGHT_CARD:
            self.robber_cause = "knight"
        elif kind is ActionType.MOVE_ROBBER:
            state = self.env.game.state
            coordinate, victim, _ = step.action.value
            moves.append(
                {
                    "game": game_id,
                    "turn": step.turn,
                    "seat": state.colors.index(step.action.color),
                    "tile": ",".join(str(c) for c in coordinate),
                    "victim_seat": state.colors.index(victim) if victim else -1,
                    "cause": self.robber_cause,
                }
            )

    def _attribute(
        self,
        step: "StepResult",
        tallies: dict[Color, PlayerTally],
        rolls: Counter,
        trades: list[dict[str, Any]],
        bank: list[dict[str, Any]],
        game_id: int,
    ) -> None:
        """Credit one step's hand changes and builds to their cause.

        Args:
            step: What the step did.
            tallies: Per-player totals, updated in place.
            rolls: Dice sums rolled so far, updated in place.
            trades: Completed player trades, appended to.
            bank: Bank and port trades, appended to.
            game_id: The game's identifier.
        """
        state = self.env.game.state
        seat = {color: index for index, color in enumerate(state.colors)}
        if step.action is None:
            if step.trade is not None:
                _credit(step.deltas, tallies, "player_got", "player_given")
                trades.append(_trade_row(game_id, step, seat))
            return
        kind = step.action.action_type
        actor = step.action.color
        tally = tallies[actor]
        if kind is ActionType.ROLL:
            rolls[sum(step.action.value)] += 1
            _credit(step.deltas, tallies, "produced", None)
        elif kind is ActionType.BUILD_SETTLEMENT and step.initial:
            tally.openings.append(step.action.value)
            _credit(step.deltas, tallies, "starting", None)
        elif kind is ActionType.BUILD_SETTLEMENT:
            tally.built("settlement", step.turn)
        elif kind is ActionType.BUILD_ROAD and not step.initial:
            tally.built("free_road" if step.free_road else "road", step.turn)
        elif kind is ActionType.BUILD_CITY:
            tally.built("city", step.turn)
        elif kind is ActionType.BUY_DEVELOPMENT_CARD:
            tally.built("dev_card", step.turn)
        elif kind is ActionType.MARITIME_TRADE:
            tally.built("bank_trade", step.turn)
            _credit(step.deltas, tallies, "bank_got", "bank_given")
            bank.append(_bank_row(game_id, step, seat[actor]))
        elif kind is ActionType.MOVE_ROBBER:
            _credit(step.deltas, tallies, "stolen", "robbed")
        elif kind is ActionType.DISCARD:
            _credit(step.deltas, tallies, None, "discarded")
        elif kind is ActionType.PLAY_MONOPOLY:
            tally.dev_played["MONOPOLY"] += 1
            _credit(step.deltas, tallies, "monopoly_got", "monopoly_lost")
        elif kind is ActionType.PLAY_YEAR_OF_PLENTY:
            tally.dev_played["YEAR_OF_PLENTY"] += 1
            _credit(step.deltas, tallies, "plenty_got", None)
        elif kind is ActionType.PLAY_KNIGHT_CARD:
            tally.dev_played["KNIGHT"] += 1
        elif kind is ActionType.PLAY_ROAD_BUILDING:
            tally.dev_played["ROAD_BUILDING"] += 1

    def _record(
        self,
        game_id: int,
        seed: int,
        board: dict[str, Any],
        tallies: dict[Color, PlayerTally],
        rolls: Counter,
        trades: list[dict[str, Any]],
        bank: list[dict[str, Any]],
        labels: dict[str, str],
    ) -> GameRecord:
        """Assemble the finished game's rows.

        Args:
            game_id: The game's identifier.
            seed: Game seed.
            board: The board as `describe_board` gives it.
            tallies: Per-player totals.
            rolls: Dice sums rolled.
            trades: Completed player trades.
            bank: Bank and port trades.
            labels: Each seat's agent name, by agent name.

        Returns:
            The record.
        """
        env = self.env
        state = env.game.state
        winner = env.game.winning_color()
        label_by_color = {env.color_of(a): labels[a] for a in env.possible_agents}
        catan_map = state.board.map
        players = [
            _player_row(
                game_id,
                state,
                catan_map,
                color,
                seat,
                tallies[color],
                winner,
                label_by_color[color],
            )
            for seat, color in enumerate(state.colors)
        ]
        game = {
            "game": game_id,
            "seed": seed,
            "turns": state.num_turns,
            "truncated": winner is None,
            "winner_seat": state.colors.index(winner) if winner is not None else -1,
            "player_trades": len(trades),
            "offers": len(env.trades.history) if env.trades is not None else 0,
            "bank_trades": len(bank),
            "board": json.dumps(board),
            **{f"board_pips_{r}": board["pips"][r] for r in RESOURCES},
            "scarce_resource": min(RESOURCES, key=lambda r: board["pips"][r]),
            **{f"rolled_{total}": rolls[total] for total in DICE_SUMS},
        }
        return GameRecord(game, players, trades, bank)


@dataclass(frozen=True)
class StepResult:
    """What one environment step did.

    Attributes:
        action: The engine action it ran, or `None`.
        trade: The completed player trade it closed, or `None`.
        deltas: Change in each player's hand, by colour, in `RESOURCES` order.
        initial: Whether the action was part of the opening placement.
        free_road: Whether a road built in the step was free (Road
            Building).
        turn: The turn the step happened in.
    """

    action: Any
    trade: Any
    deltas: dict[Color, np.ndarray]
    initial: bool
    free_road: bool
    turn: int


@dataclass(frozen=True)
class _Step:
    """The state just before a step, to compare against afterwards.

    Attributes:
        actions: Engine actions logged so far.
        offers: Closed trade offers so far.
        hands: Each player's hand, in `RESOURCES` order.
        initial: Whether the game was in its opening placement.
        free_road: Whether the next road is free (Road Building).
        turn: The current turn.
    """

    actions: int
    offers: int
    hands: dict[Color, np.ndarray]
    initial: bool
    free_road: bool
    turn: int

    @classmethod
    def capture(cls, env: CatanAECEnv) -> "_Step":
        """Snapshot the environment before a step.

        Args:
            env: The environment.

        Returns:
            The snapshot.
        """
        state = env.game.state
        return cls(
            actions=len(state.actions),
            offers=len(env.trades.history) if env.trades is not None else 0,
            hands=hands(state),
            initial=bool(state.is_initial_build_phase),
            free_road=bool(state.is_road_building),
            turn=state.num_turns,
        )

    def finish(self, env: CatanAECEnv) -> StepResult:
        """Compare the environment after the step with the snapshot.

        Args:
            env: The environment, after the step.

        Returns:
            What the step did.
        """
        state = env.game.state
        new = state.actions[self.actions :]
        history = env.trades.history if env.trades is not None else []
        closed = history[self.offers :]
        trade = next((record for record in closed if record.partner), None)
        after = hands(state)
        return StepResult(
            action=new[0] if new else None,
            trade=trade,
            deltas={color: after[color] - self.hands[color] for color in after},
            initial=self.initial,
            free_road=self.free_road,
            turn=self.turn,
        )


def hands(state: State) -> dict[Color, np.ndarray]:
    """Read every player's resource hand.

    Args:
        state: Catanatron's game state.

    Returns:
        Counts in `RESOURCES` order, by colour.
    """
    return {
        color: np.array(
            [
                state.player_state[f"{player_key(state, color)}_{r}_IN_HAND"]
                for r in RESOURCES
            ]
        )
        for color in state.colors
    }


def describe_board(catan_map: CatanMap, robber: tuple[int, int, int]) -> dict:
    """Describe a board's tiles, ports and resource supply as plain values.

    Args:
        catan_map: The map.
        robber: The robber's starting tile coordinate (the desert).

    Returns:
        `tiles` (coordinate, resource or `"DESERT"`, number), `ports` (one
        per port: resource or `"ANY"` for 3:1, and its two land node ids),
        `pips` (total
        dice pips on each resource's tiles) and `robber`.
    """
    tiles = [
        {
            "coordinate": list(coordinate),
            "resource": tile.resource or "DESERT",
            "number": tile.number,
        }
        for coordinate, tile in sorted(catan_map.land_tiles.items())
    ]
    pips = dict.fromkeys(RESOURCES, 0)
    for tile in catan_map.land_tiles.values():
        if tile.resource is not None:
            pips[tile.resource] += PIPS[tile.number]
    ports = []
    for _, port in sorted(catan_map.ports_by_id.items()):
        refs = PORT_DIRECTION_TO_NODEREFS[port.direction]
        ports.append(
            {
                "resource": port.resource or "ANY",
                "nodes": sorted(port.nodes[ref] for ref in refs),
            }
        )
    return {"tiles": tiles, "ports": ports, "pips": pips, "robber": list(robber)}


def node_pips(catan_map: CatanMap, node: int) -> dict[str, int]:
    """Total dice pips per resource on the tiles around a node.

    Args:
        catan_map: The map.
        node: Node id.

    Returns:
        Pips by resource; resources not adjacent are absent.
    """
    pips: Counter = Counter()
    for tile in catan_map.adjacent_tiles[node]:
        if tile.resource is not None:
            pips[tile.resource] += PIPS[tile.number]
    return dict(pips)


def node_port(catan_map: CatanMap, node: int) -> str:
    """Name the port at a node.

    Args:
        catan_map: The map.
        node: Node id.

    Returns:
        The port's resource, `"ANY"` for a 3:1 port, or `""` for none.
    """
    for resource, nodes in catan_map.port_nodes.items():
        if node in nodes:
            return resource or "ANY"
    return ""


def _credit(
    deltas: dict[Color, np.ndarray],
    tallies: dict[Color, PlayerTally],
    gains: str | None,
    losses: str | None,
) -> None:
    """Add a step's hand changes to the named flows.

    Args:
        deltas: Hand change per colour, in `RESOURCES` order.
        tallies: Per-player totals, updated in place.
        gains: Flow that receives positive changes, or `None` to ignore them.
        losses: Flow that receives negative changes (as positive counts), or
            `None` to ignore them.
    """
    for color, delta in deltas.items():
        flows = tallies[color].flows
        for resource, change in zip(RESOURCES, delta):
            if change > 0 and gains:
                flows[gains][resource] += int(change)
            elif change < 0 and losses:
                flows[losses][resource] -= int(change)


def _trade_row(game_id: int, step: StepResult, seat: dict[Color, int]) -> dict:
    """Describe one completed player trade.

    Args:
        game_id: The game's identifier.
        step: The step that closed it.
        seat: Play-order position by colour.

    Returns:
        The row.
    """
    record = step.trade
    return {
        "game": game_id,
        "turn": step.turn,
        "proposer_seat": seat[record.proposer],
        "partner_seat": seat[record.partner],
        "give": "+".join(record.offer.give),
        "want": "+".join(record.offer.want),
        "accepted_by": sum(record.responses.values()),
    }


def _bank_row(game_id: int, step: StepResult, seat: int) -> dict:
    """Describe one trade with the bank or a port.

    Args:
        game_id: The game's identifier.
        step: The step that made it.
        seat: The trader's play-order position.

    Returns:
        The row.
    """
    delta = step.deltas[step.action.color]
    given = int(-delta[delta < 0].sum())
    return {
        "game": game_id,
        "turn": step.turn,
        "seat": seat,
        "ratio": given,
        "give": RESOURCES[int(np.argmin(delta))],
        "get": RESOURCES[int(np.argmax(delta))],
    }


def _player_row(
    game_id: int,
    state: State,
    catan_map: CatanMap,
    color: Color,
    seat: int,
    tally: PlayerTally,
    winner: Color | None,
    label: str,
) -> dict[str, Any]:
    """Describe one player's game.

    Args:
        game_id: The game's identifier.
        state: The final game state.
        catan_map: The map.
        color: The player.
        seat: Play-order position (0 rolls first).
        tally: The player's running totals.
        winner: The winning colour, or `None` if truncated.
        label: The name of the agent that played this seat.

    Returns:
        The row.
    """
    key = player_key(state, color)
    ps = state.player_state
    buildings = state.buildings_by_color[color]
    settlements = len(buildings.get("SETTLEMENT", []))
    cities = len(buildings.get("CITY", []))
    row: dict[str, Any] = {
        "game": game_id,
        "seat": seat,
        "color": color.value,
        "agent": label,
        "won": color is winner,
        "victory_points": ps[f"{key}_ACTUAL_VICTORY_POINTS"],
        "settlements": settlements,
        "cities": cities,
        "longest_road": bool(ps[f"{key}_HAS_ROAD"]),
        "largest_army": bool(ps[f"{key}_HAS_ARMY"]),
        "vp_cards": ps[f"{key}_VICTORY_POINT_IN_HAND"]
        + ps[f"{key}_PLAYED_VICTORY_POINT"],
        "road_length": ps[f"{key}_LONGEST_ROAD_LENGTH"],
    }
    row.update(_opening_columns(catan_map, tally.openings))
    for kind in BUILD_KINDS:
        row[f"built_{kind}"] = tally.builds[kind]
        row[f"first_{kind}_turn"] = tally.first_turn.get(kind, -1)
    for card in DEV_CARDS[:-1]:
        row[f"played_{card}"] = tally.dev_played[card]
    for name, counts in tally.flows.items():
        for resource in RESOURCES:
            row[f"{name}_{resource}"] = counts[resource]
    return row


def _opening_columns(catan_map: CatanMap, openings: list[int]) -> dict[str, Any]:
    """Describe a player's two opening settlements.

    Args:
        catan_map: The map.
        openings: Opening settlement node ids, in placement order.

    Returns:
        Node ids, pips per settlement and per resource, the combination of
        resources touched, the best port, and whether a 6 or 8 is touched.
    """
    first, second = (openings + [-1, -1])[:2]
    per_node = [
        node_pips(catan_map, node) if node >= 0 else {} for node in (first, second)
    ]
    totals: Counter = Counter()
    for pips in per_node:
        totals.update(pips)
    numbers = {
        tile.number
        for node in (first, second)
        if node >= 0
        for tile in catan_map.adjacent_tiles[node]
        if tile.number is not None
    }
    ports = [node_port(catan_map, node) for node in (first, second) if node >= 0]
    return {
        "opening_1": first,
        "opening_2": second,
        "opening_1_pips": sum(per_node[0].values()),
        "opening_2_pips": sum(per_node[1].values()),
        "opening_pips": sum(totals.values()),
        **{f"opening_pips_{r}": totals[r] for r in RESOURCES},
        "opening_resources": "+".join(r for r in RESOURCES if totals[r]),
        "opening_port": next((p for p in ports if p), ""),
        "opening_6_or_8": bool(numbers & {6, 8}),
    }
