"""Simulate many recorded games in parallel and save them as Parquet tables.

Every seat is played by policies (or baseline bots) named in a
`SimulationConfig`. Worker processes each play a chunk of games with
`GameRecorder` and return their rows; the parent writes one Parquet file per
table and chunk under `<output>/<table>/`, so a long simulation can be
stopped and its finished chunks kept, and later runs add more chunks.

Tables: `games`, `players`, `trades` (completed player trades),
`bank_trades` (trades with the bank or a port) and `robber_moves`. See
`recorder` for columns.
"""

import json
import multiprocessing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from catan_bots.analytics.recorder import GameRecord, GameRecorder
from catan_bots.analytics.timeline import TimelineWatcher
from catan_bots.envs import CatanAECEnv
from catan_bots.rules.trading import DEFAULT_TRADING_RULES
from catan_bots.training.architectures import policy_from_snapshot
from catan_bots.training.league import OpponentFactory, load_snapshot, opponent_plan

TABLES = ("games", "players", "trades", "bank_trades", "robber_moves")


@dataclass(frozen=True)
class SimulationConfig:
    """What to simulate.

    Attributes:
        seats: Who plays each seat: a policy file or baseline name per seat,
            or one entry for every seat. Seats rotate between games, so no
            agent keeps one play-order position.
        games: Games to play.
        workers: Worker processes.
        chunk_size: Games per chunk (one Parquet file per table per chunk).
        seed: First game seed; game `i` uses `seed + i`.
        deterministic: Make policies pick their most likely action instead
            of sampling, as they do in training.
        turn_limit: Turns after which a game is truncated.
        evaluator: A policy file whose value head scores every seat through
            the game (see `timeline`), adding the `events` and `snapshots`
            tables; empty to skip. It does not affect play, so a simulation
            with an evaluator plays the same games as one without.
    """

    seats: tuple[str, ...]
    games: int
    workers: int = 4
    chunk_size: int = 500
    seed: int = 0
    deterministic: bool = False
    turn_limit: int = 1000
    evaluator: str = ""

    def seat_specs(self, players: int) -> tuple[str, ...]:
        """Expand `seats` to one entry per seat.

        Args:
            players: Seats per game.

        Returns:
            A spec per seat.

        Raises:
            ValueError: If `seats` has neither one entry nor one per seat.
        """
        if len(self.seats) == 1:
            return self.seats * players
        if len(self.seats) != players:
            raise ValueError(f"Give one seat spec or {players}, not {len(self.seats)}.")
        return self.seats


@dataclass(frozen=True)
class Chunk:
    """A slice of the simulation for one worker task.

    Attributes:
        index: Chunk number, used in file names.
        first_game: Index of its first game.
        games: Games in the chunk.
    """

    index: int
    first_game: int
    games: int


@dataclass
class _WorkerState:
    """Per-process objects, built once by `_init_worker`.

    Attributes:
        config: The simulation's configuration.
        recorder: Plays and records games.
        factory: Loads policies and builds baseline bots.
        specs: Who plays each seat before rotation.
    """

    config: SimulationConfig
    recorder: GameRecorder
    factory: OpponentFactory = field(default_factory=OpponentFactory)
    specs: tuple[str, ...] = ()


_STATE: _WorkerState | None = None


def chunks(config: SimulationConfig) -> list[Chunk]:
    """Split the simulation into chunks.

    Args:
        config: The simulation's configuration.

    Returns:
        Chunks covering every game once, in order.
    """
    starts = range(0, config.games, config.chunk_size)
    return [
        Chunk(i, start, min(config.chunk_size, config.games - start))
        for i, start in enumerate(starts)
    ]


def simulate(config: SimulationConfig, output: Path) -> int:
    """Play the simulation in parallel and write its tables.

    Chunks whose files already exist are skipped, so rerunning an
    interrupted simulation finishes it.

    Args:
        config: The simulation's configuration.
        output: Directory for the tables and `simulation.json`.

    Returns:
        Games played by this call.

    Raises:
        ValueError: If `output` holds a simulation with other settings.
    """
    output.mkdir(parents=True, exist_ok=True)
    _check_settings(config, output)
    todo = [c for c in chunks(config) if not _chunk_done(output, c)]
    if not todo:
        return 0
    context = multiprocessing.get_context("spawn")
    with context.Pool(config.workers, _init_worker, (asdict(config),)) as pool:
        for chunk, records in pool.imap_unordered(_play_chunk, todo):
            write_chunk(output, chunk, records)
            print(f"chunk {chunk.index}: {chunk.games} games", flush=True)
    return sum(c.games for c in todo)


def write_chunk(output: Path, chunk: Chunk, records: list[GameRecord]) -> None:
    """Write one chunk's rows, one Parquet file per table.

    The `games` file is written last, so it marks the chunk complete.

    Args:
        output: The simulation's directory.
        chunk: The chunk.
        records: Its games' records.
    """
    names = [name for name in records[0].tables() if name != "games"] + ["games"]
    rows = {name: [row for r in records for row in r.tables()[name]] for name in names}
    for table, table_rows in rows.items():
        directory = output / table
        directory.mkdir(exist_ok=True)
        path = directory / f"chunk_{chunk.index:05d}.parquet"
        temporary = path.with_suffix(".tmp")
        pl.DataFrame(table_rows, infer_schema_length=None).write_parquet(temporary)
        temporary.replace(path)


def load_table(output: Path, table: str) -> pl.DataFrame:
    """Read every chunk of one table.

    Args:
        output: The simulation's directory.
        table: One of `TABLES`.

    Returns:
        The table, empty if no chunk has rows.
    """
    files = sorted((output / table).glob("chunk_*.parquet"))
    frames = [pl.read_parquet(f) for f in files]
    frames = [f for f in frames if f.height]
    return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()


def _chunk_done(output: Path, chunk: Chunk) -> bool:
    """Check whether a chunk was already written.

    Args:
        output: The simulation's directory.
        chunk: The chunk.

    Returns:
        True if its `games` file exists.
    """
    return (output / "games" / f"chunk_{chunk.index:05d}.parquet").exists()


def _check_settings(config: SimulationConfig, output: Path) -> None:
    """Save the settings, or check they match those already saved.

    Args:
        config: The simulation's configuration.
        output: The simulation's directory.

    Raises:
        ValueError: If saved settings differ in anything but `games` or
            `workers`.
    """
    path = output / "simulation.json"
    wanted = asdict(config)
    if path.exists():
        saved = json.loads(path.read_text())
        ignore = {"games", "workers"}
        changed = {
            k for k in wanted if k not in ignore and saved.get(k) != _plain(wanted[k])
        }
        if changed:
            raise ValueError(f"{output} was simulated with other {sorted(changed)}.")
    path.write_text(json.dumps(_plain(wanted), indent=2) + "\n")


def _plain(value: Any) -> Any:
    """Convert tuples to lists, as JSON stores them.

    Args:
        value: A settings value or dict of them.

    Returns:
        The same value with tuples as lists.
    """
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return list(value)
    return value


def _init_worker(values: dict[str, Any]) -> None:
    """Build this process's environment and recorder.

    Args:
        values: `SimulationConfig` as a dict.
    """
    global _STATE
    torch.set_num_threads(1)
    config = SimulationConfig(**{**values, "seats": tuple(values["seats"])})
    env = CatanAECEnv(
        num_players=4,
        trading=DEFAULT_TRADING_RULES,
        turn_limit=config.turn_limit,
    )
    watchers = ()
    if config.evaluator:
        watchers = (
            TimelineWatcher(policy_from_snapshot(load_snapshot(config.evaluator))),
        )
    _STATE = _WorkerState(
        config,
        GameRecorder(env, watchers),
        specs=config.seat_specs(len(env.possible_agents)),
    )


def _play_chunk(chunk: Chunk) -> tuple[Chunk, list[GameRecord]]:
    """Play one chunk in this worker.

    Args:
        chunk: The chunk.

    Returns:
        The chunk and its records.
    """
    state = _STATE
    config = state.config
    env = state.recorder.env
    records = []
    for game in range(chunk.first_game, chunk.first_game + chunk.games):
        seed = config.seed + game
        specs = np.roll(state.specs, game % len(state.specs))
        agents = {
            agent: state.factory.build(opponent_plan(str(spec)), config.deterministic)
            for agent, spec in zip(env.possible_agents, specs)
        }
        labels = dict(zip(env.possible_agents, (str(s) for s in specs)))
        seed_game(seed)
        records.append(state.recorder.play(agents, labels, seed, game))
    return chunk, records


def seed_game(seed: int) -> None:
    """Seed the random number generators a game's sampled moves draw from.

    Called after the players are built: loading a policy builds a network,
    which draws random initial weights, so seeding first would make a
    worker's first game differ from a replay of it. Dice and the board come
    from the environment's own seeded reset.

    Args:
        seed: The game's seed.
    """
    torch.manual_seed(seed)
    np.random.seed(seed % (1 << 32))
