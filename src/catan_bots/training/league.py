"""Who sits at the table: the current policy, past snapshots, or baselines.

Pure self-play in a four-player game can drift into strategies that only beat
copies of the latest policy. Mixing in past versions of itself and fixed
baseline bots keeps the learner honest — the same idea as OpenAI Five playing
most games against itself and some against past versions.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from catan_bots.training.agents import BASELINES, Agent, PolicyAgent, make_baseline
from catan_bots.training.architectures import policy_from_snapshot
from catan_bots.training.policy import ActorCritic

LEARNER = "learner"
SNAPSHOT = "snapshot"
BASELINE = "baseline"
TEMPORARY_SUFFIX = ".tmp"


@dataclass(frozen=True)
class SeatPlan:
    """Who plays one seat in one game.

    Attributes:
        kind: `"learner"`, `"snapshot"` or `"baseline"`.
        name: Snapshot file path or baseline name; empty for the learner.
    """

    kind: str
    name: str = ""

    @property
    def is_learner(self) -> bool:
        """Whether this seat is played, and learned from, by the current policy."""
        return self.kind == LEARNER


def opponent_plan(spec: str) -> SeatPlan:
    """Interpret an opponent named in a config or on the command line.

    Args:
        spec: A baseline name, or the path of a policy file (a league snapshot
            or a run's checkpoint).

    Returns:
        A baseline plan if `spec` names a baseline, otherwise a snapshot plan.
    """
    if spec in BASELINES:
        return SeatPlan(BASELINE, spec)
    return SeatPlan(SNAPSHOT, spec)


def load_snapshot(path: str | Path) -> dict[str, Any]:
    """Load a policy snapshot from a league snapshot or a full checkpoint.

    Args:
        path: The file.

    Returns:
        The snapshot `architectures.policy_from_snapshot` accepts.
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    return state.get("policy", state)


class League:
    """Past snapshots of the policy, kept on disk.

    Attributes:
        directory: Where snapshot files live.
        max_snapshots: Snapshots kept; adding beyond this drops the oldest.
    """

    def __init__(self, directory: Path, max_snapshots: int) -> None:
        """Open a league directory, picking up snapshots already in it.

        Partial files left by a run interrupted mid-save are deleted; they
        were never renamed into place, so no complete snapshot is lost.

        Args:
            directory: Snapshot directory; created if missing.
            max_snapshots: Snapshots to keep.
        """
        self.directory = directory
        self.max_snapshots = max_snapshots
        directory.mkdir(parents=True, exist_ok=True)
        for partial in directory.glob(f"*{TEMPORARY_SUFFIX}"):
            partial.unlink()

    @property
    def snapshots(self) -> list[Path]:
        """Snapshot files, oldest first."""
        return sorted(self.directory.glob("snapshot_*.pt"))

    def add(self, policy: ActorCritic, iteration: int) -> Path:
        """Save the policy as a new snapshot, dropping the oldest beyond the limit.

        The file is written under a temporary name and renamed into place, so
        an interrupted save never leaves a truncated snapshot for workers or a
        resumed run to load.

        Args:
            policy: The current policy.
            iteration: Training iteration, used in the file name.

        Returns:
            The new snapshot's path.
        """
        path = self.directory / f"snapshot_{iteration:07d}.pt"
        temporary = path.with_name(path.name + TEMPORARY_SUFFIX)
        torch.save(policy.snapshot(), temporary)
        os.replace(temporary, path)
        for stale in self.snapshots[: -self.max_snapshots]:
            stale.unlink()
        return path


class LineupSampler:
    """Draw who sits in each seat for a game.

    With probability `self_play_fraction` every seat is the learner.
    Otherwise one to `num_players - 1` seats are replaced: each by a
    baseline with probability `baseline_seat_fraction` (always, while there
    are no snapshots yet), else by a past snapshot. At least one seat is
    always the learner.

    With `fixed_opponents`, every game instead has one learner seat, chosen
    at random, and every other seat is drawn from that list.

    With `anchor_opponents`, a share `anchor_fraction` of the league's
    lineups then hand one learner seat, chosen at random, to an opponent
    drawn from that list, as long as another learner seat remains.

    Attributes:
        num_players: Seats per game.
        self_play_fraction: Share of games with the learner in every seat.
        baseline_seat_fraction: Share of replaced seats given to baselines.
        baselines: Baseline names to draw from.
        snapshots: Snapshot paths to draw from.
        fixed_opponents: Opponents that fill every non-learner seat; empty
            to use the league.
        anchor_opponents: Opponents that may take one learner seat.
        anchor_fraction: Share of lineups that seat an anchor opponent.
    """

    def __init__(
        self,
        num_players: int,
        self_play_fraction: float,
        baseline_seat_fraction: float,
        baselines: tuple[str, ...],
        snapshots: list[str],
        rng: np.random.Generator,
        fixed_opponents: tuple[str, ...] = (),
        anchor_opponents: tuple[str, ...] = (),
        anchor_fraction: float = 0.0,
    ) -> None:
        """Configure the sampler.

        Args:
            num_players: Seats per game.
            self_play_fraction: Share of games with the learner everywhere.
            baseline_seat_fraction: Share of replaced seats given to baselines.
            baselines: Baseline names to draw from.
            snapshots: Snapshot paths to draw from.
            rng: Generator for the draws.
            fixed_opponents: Baseline names or policy files that fill every
                non-learner seat; empty to use the league.
            anchor_opponents: Baseline names or policy files that may take
                one learner seat.
            anchor_fraction: Share of lineups that seat an anchor opponent.
        """
        self.num_players = num_players
        self.self_play_fraction = self_play_fraction
        self.baseline_seat_fraction = baseline_seat_fraction
        self.baselines = baselines
        self.snapshots = snapshots
        self.rng = rng
        self.fixed_opponents = fixed_opponents
        self.anchor_opponents = anchor_opponents
        self.anchor_fraction = anchor_fraction

    def sample(self) -> list[SeatPlan]:
        """Draw one game's seating.

        Returns:
            A plan per seat, indexed like the environment's agents.
        """
        if self.fixed_opponents:
            return self._fixed_lineup()
        lineup = self._league_lineup()
        if self.anchor_opponents and self.rng.random() < self.anchor_fraction:
            self._seat_anchor(lineup)
        return lineup

    def _league_lineup(self) -> list[SeatPlan]:
        """Draw a seating from self-play, snapshots and baselines.

        Returns:
            A plan per seat, indexed like the environment's agents.
        """
        lineup = [SeatPlan(LEARNER)] * self.num_players
        no_opponents = not self.baselines and not self.snapshots
        if no_opponents or self.rng.random() < self.self_play_fraction:
            return lineup
        replaced = int(self.rng.integers(1, self.num_players))
        for seat in self.rng.choice(self.num_players, size=replaced, replace=False):
            lineup[seat] = self._opponent()
        return lineup

    def _seat_anchor(self, lineup: list[SeatPlan]) -> None:
        """Give one learner seat to an anchor opponent, keeping another learner.

        Args:
            lineup: The seating to change in place.
        """
        learners = [seat for seat, plan in enumerate(lineup) if plan.is_learner]
        if len(learners) < 2:
            return
        seat = int(self.rng.choice(learners))
        lineup[seat] = opponent_plan(str(self.rng.choice(self.anchor_opponents)))

    def _fixed_lineup(self) -> list[SeatPlan]:
        """Seat one learner at random and fixed opponents everywhere else.

        Returns:
            A plan per seat, indexed like the environment's agents.
        """
        lineup = [
            opponent_plan(str(self.rng.choice(self.fixed_opponents)))
            for _ in range(self.num_players)
        ]
        lineup[int(self.rng.integers(self.num_players))] = SeatPlan(LEARNER)
        return lineup

    def _opponent(self) -> SeatPlan:
        """Draw one opponent for a replaced seat.

        Returns:
            A baseline or snapshot plan.
        """
        use_baseline = not self.snapshots or (
            self.baselines and self.rng.random() < self.baseline_seat_fraction
        )
        if use_baseline:
            return SeatPlan(BASELINE, str(self.rng.choice(self.baselines)))
        return SeatPlan(SNAPSHOT, str(self.rng.choice(self.snapshots)))


class OpponentFactory:
    """Turn seat plans into agents, loading each snapshot from disk once.

    Attributes:
        max_cached: Snapshot policies kept in memory.
    """

    def __init__(self, max_cached: int = 32) -> None:
        """Create an empty factory.

        Args:
            max_cached: Snapshot policies kept in memory.
        """
        self.max_cached = max_cached
        self._policies: dict[str, ActorCritic] = {}

    def build(self, plan: SeatPlan, deterministic: bool = False) -> Agent:
        """Create the agent for a non-learner seat.

        Args:
            plan: A snapshot or baseline plan.
            deterministic: Make a snapshot's policy take its most likely
                action instead of sampling; baselines ignore it.

        Returns:
            A fresh agent for one game.

        Raises:
            ValueError: If asked to build the learner, which the caller plays.
        """
        if plan.kind == SNAPSHOT:
            return PolicyAgent(self._policy(plan.name), deterministic)
        if plan.kind == BASELINE:
            return make_baseline(plan.name)
        raise ValueError("The learner seat is played by the caller.")

    def _policy(self, path: str) -> ActorCritic:
        """Load a policy file, caching it and evicting the oldest beyond the limit.

        Args:
            path: A league snapshot or a run's checkpoint.

        Returns:
            The file's network.
        """
        if path not in self._policies:
            if len(self._policies) >= self.max_cached:
                self._policies.pop(next(iter(self._policies)))
            self._policies[path] = policy_from_snapshot(load_snapshot(path))
        return self._policies[path]
