"""Run, checkpoint and resume a self-play training run.

A run lives in one directory:

    runs/<run_name>-<timestamp>/
    ├── config.json          every setting, reloadable
    ├── metadata.json        git commit, machine, versions, start time, and
    │                        the parent run if it was forked
    ├── checkpoints/latest.pt
    ├── league/snapshot_*.pt past policies used as opponents
    ├── metrics.jsonl        one line per iteration
    ├── eval.jsonl           one line per evaluation
    ├── train.log            console output, warnings and any error
    └── tensorboard/         the same metrics for TensorBoard

Checkpoints are written atomically (to a temporary file, then renamed), so a
run interrupted at any moment — a sleeping laptop, a reclaimed cloud machine
— resumes from its last checkpoint.
"""

import json
import logging
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from catan_bots.training import workers
from catan_bots.training.architectures import build_policy
from catan_bots.training.config import TrainingConfig
from catan_bots.training.evaluator import EvaluationResult, Evaluator
from catan_bots.training.league import League
from catan_bots.training.ppo import PPOUpdater
from catan_bots.training.rollout import RolloutBatch, RolloutStats

LOGGER = logging.getLogger(__name__)
CHECKPOINT_NAME = "latest.pt"
LOG_NAME = "train.log"


class Trainer:
    """Own one training run: its policy, optimiser, league and files.

    Create with `Trainer.create` for a new run or `Trainer.resume` to
    continue one, then call `train`.

    Attributes:
        config: The run's configuration.
        run_dir: The run's directory.
        policy: The policy being trained.
        updater: PPO updates for the policy.
        league: Past snapshots used as opponents.
        iteration: Updates completed.
        global_step: Learner decisions trained on.
    """

    def __init__(self, config: TrainingConfig, run_dir: Path) -> None:
        """Build the run's policy and optimiser; use `create` or `resume`.

        Args:
            config: The run's configuration.
            run_dir: The run's directory, which must exist.

        Raises:
            FileNotFoundError: If an `eval_references` file does not exist,
                so a long run fails at the start rather than at its first
                evaluation.
        """
        _check_references(config.eval_references)
        self.config = config
        self.run_dir = run_dir
        env = workers.make_env(config)
        torch.manual_seed(config.seed)
        self.policy = build_policy(config, env)
        self.updater = PPOUpdater(self.policy, config)
        self.league = League(run_dir / "league", config.max_snapshots)
        self.rng = np.random.default_rng(config.seed)
        self.iteration = 0
        self.global_step = 0
        self._evaluated_at = -1

    @classmethod
    def create(cls, config: TrainingConfig) -> "Trainer":
        """Start a new run in a fresh, timestamped directory.

        Args:
            config: The run's configuration.

        Returns:
            The trainer, ready to `train`.

        Raises:
            FileNotFoundError: If an `eval_references` file does not exist;
                no run directory is created.
        """
        _check_references(config.eval_references)
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        run_dir = Path(config.output_dir) / f"{config.run_name}-{stamp}"
        (run_dir / "checkpoints").mkdir(parents=True)
        config.save(run_dir / "config.json")
        (run_dir / "metadata.json").write_text(
            json.dumps(run_metadata(config), indent=2) + "\n"
        )
        return cls(config, run_dir)

    @classmethod
    def resume(
        cls, run_dir: Path, overrides: dict[str, Any] | None = None
    ) -> "Trainer":
        """Continue a run from its latest checkpoint.

        Args:
            run_dir: The run's directory.
            overrides: Settings to change, such as `total_steps` to train
                longer or `num_workers` on a different machine. Saved back to
                `config.json`.

        Log records written after the checkpoint (by a run that stopped
        between checkpoints) are dropped, since those iterations are trained
        again.

        Returns:
            The trainer, restored and ready to `train`.

        Raises:
            FileNotFoundError: If the run has no checkpoint yet.
        """
        config = apply_overrides(run_dir, overrides or {})
        trainer = cls(config, run_dir)
        trainer._restore(
            torch.load(run_dir / "checkpoints" / CHECKPOINT_NAME, weights_only=False)
        )
        return trainer

    @property
    def checkpoint_path(self) -> Path:
        """Where the latest checkpoint is written."""
        return self.run_dir / "checkpoints" / CHECKPOINT_NAME

    def train(self) -> Path:
        """Train until `total_steps`, checkpointing and evaluating on schedule.

        Progress lines, warnings and the traceback of any error that stops
        training are also appended to `train.log` in the run directory, so
        they survive a closed terminal.

        Returns:
            The final checkpoint's path.
        """
        handler = self._open_log()
        try:
            return self._train()
        except BaseException:
            LOGGER.exception("Training stopped at iteration %d.", self.iteration)
            raise
        finally:
            _close_log(handler)

    def _open_log(self) -> logging.Handler:
        """Start copying log records and warnings to the run's `train.log`.

        Returns:
            The file handler, for `_close_log`.
        """
        handler = logging.FileHandler(self.run_dir / LOG_NAME)
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        )
        logging.getLogger().addHandler(handler)
        logging.captureWarnings(True)
        return handler

    def _train(self) -> Path:
        """Run the training loop; `train` wraps it with logging.

        Returns:
            The final checkpoint's path.
        """
        config = self.config
        writer = SummaryWriter(
            self.run_dir / "tensorboard", purge_step=self.iteration + 1
        )
        LOGGER.info("Run directory: %s", self.run_dir)
        with workers.make_pool(config, config.num_workers) as pool:
            evaluator = Evaluator(pool, config.num_workers, config.num_players)
            while self.global_step < config.total_steps:
                self._iterate(pool, writer)
                self._on_schedule(evaluator, writer)
            self.save_checkpoint()
            if config.eval_every and self._evaluated_at != self.iteration:
                self._evaluate(evaluator, writer)
        writer.close()
        LOGGER.info("Finished at step %s: %s", self.global_step, self.checkpoint_path)
        return self.checkpoint_path

    def _iterate(self, pool: Any, writer: SummaryWriter) -> None:
        """Collect one batch of games and update the policy once.

        The learning rate is set from the schedule before the update.

        Args:
            pool: Worker pool.
            writer: TensorBoard writer.
        """
        started = time.perf_counter()
        self.iteration += 1
        batch, stats = self._collect(pool)
        collected = time.perf_counter()
        self.updater.set_learning_rate(self.config.learning_rate_at(self.global_step))
        metrics = self.updater.update(batch, self.rng)
        self.global_step += len(batch)
        timing = {
            "collect_seconds": collected - started,
            "update_seconds": time.perf_counter() - collected,
        }
        self._log(writer, stats, metrics, timing)

    def _on_schedule(self, evaluator: Evaluator, writer: SummaryWriter) -> None:
        """Snapshot, checkpoint and evaluate when their intervals come round.

        Args:
            evaluator: Evaluator bound to the worker pool.
            writer: TensorBoard writer.
        """
        config, iteration = self.config, self.iteration
        if iteration % config.snapshot_every == 0:
            self.league.add(self.policy, iteration)
        if iteration % config.checkpoint_every == 0:
            self.save_checkpoint()
        if config.eval_every and iteration % config.eval_every == 0:
            self._evaluate(evaluator, writer)

    def _collect(self, pool: Any) -> tuple[RolloutBatch, RolloutStats]:
        """Gather a batch from every worker in parallel.

        Args:
            pool: Worker pool.

        Returns:
            The combined batch and game totals.
        """
        config = self.config
        weights = self.policy.snapshot()
        snapshots = tuple(str(path) for path in self.league.snapshots)
        min_steps = math.ceil(config.steps_per_iteration / config.num_workers)
        tasks = [
            workers.CollectTask(weights, min_steps, self._seed(index), snapshots)
            for index in range(config.num_workers)
        ]
        results = pool.map(workers.collect, tasks)
        stats = RolloutStats()
        for _, worker_stats in results:
            stats.merge(worker_stats)
        return RolloutBatch.concatenate([batch for batch, _ in results]), stats

    def _seed(self, index: int) -> int:
        """Derive a distinct, reproducible seed for one worker task.

        Args:
            index: Worker index.

        Returns:
            A seed unique to this run, iteration and worker.
        """
        sequence = np.random.SeedSequence([self.config.seed, self.iteration, index])
        return int(sequence.generate_state(1)[0])

    def _evaluate(
        self, evaluator: Evaluator, writer: SummaryWriter
    ) -> list[EvaluationResult]:
        """Evaluate the policy against every configured opponent.

        Args:
            evaluator: Evaluator bound to the worker pool.
            writer: TensorBoard writer.

        Returns:
            One result per opponent.
        """
        self._evaluated_at = self.iteration
        weights = self.policy.snapshot()
        results = []
        for label, spec in self._evaluation_opponents().items():
            result = evaluator.evaluate(
                weights, spec, self.config.eval_games, self._seed(10_000), label=label
            )
            results.append(result)
            LOGGER.info("[eval %s] %s", self.iteration, result.summary())
            writer.add_scalar(
                f"eval/win_rate_vs_{label}", result.win_rate, self.global_step
            )
            self._append_jsonl(
                "eval.jsonl",
                {
                    "iteration": self.iteration,
                    "step": self.global_step,
                    "spec": spec,
                    **result.to_dict(),
                },
            )
        return results

    def _evaluation_opponents(self) -> dict[str, str]:
        """List this evaluation's opponents under stable labels.

        Baselines keep their names. Reference files are labelled
        `reference_<index>` in config order, and the oldest league snapshot
        `league_oldest`, so each keeps one TensorBoard curve even as the file
        behind `league_oldest` changes.

        Returns:
            Label to opponent spec (baseline name or policy file path).
        """
        config = self.config
        opponents = {name: name for name in config.eval_opponents}
        for index, path in enumerate(config.eval_references):
            opponents[f"reference_{index}"] = path
        snapshots = self.league.snapshots
        if config.eval_oldest_snapshot and snapshots:
            opponents["league_oldest"] = str(snapshots[0])
        return opponents

    def _log(
        self,
        writer: SummaryWriter,
        stats: RolloutStats,
        metrics: dict[str, float],
        timing: dict[str, float],
    ) -> None:
        """Record one iteration to TensorBoard, `metrics.jsonl` and the console.

        Args:
            writer: TensorBoard writer.
            stats: Game totals for the iteration.
            metrics: PPO losses and diagnostics.
            timing: Seconds spent collecting and updating.
        """
        seconds = timing["collect_seconds"] + timing["update_seconds"]
        record = {
            "iteration": self.iteration,
            "step": self.global_step,
            "games": stats.games,
            "mean_turns": stats.turns / max(stats.games, 1),
            "truncated_games": stats.truncated,
            "offers_per_game": stats.offers / max(stats.games, 1),
            "trades_per_game": stats.trades / max(stats.games, 1),
            "mixed_win_ratio": stats.mixed_learner_wins
            / max(stats.mixed_learner_expected, 1e-9),
            "decisions_per_second": stats.decisions / max(seconds, 1e-9),
            **metrics,
            **timing,
        }
        for name, value in record.items():
            if name not in ("iteration", "step"):
                writer.add_scalar(f"train/{name}", value, self.global_step)
        self._append_jsonl("metrics.jsonl", record)
        LOGGER.info(
            "iter %d | step %s | %d games, %.0f turns avg | %.0f decisions/s | "
            "win ratio vs opponents %.2f | trades/game %.1f | entropy %.2f | "
            "kl %.4f | explained var %.2f",
            self.iteration,
            f"{self.global_step:,}",
            stats.games,
            record["mean_turns"],
            record["decisions_per_second"],
            record["mixed_win_ratio"],
            record["trades_per_game"],
            metrics["entropy"],
            metrics["approx_kl"],
            metrics["explained_variance"],
        )

    def _append_jsonl(self, name: str, record: dict[str, Any]) -> None:
        """Append one JSON record to a log file in the run directory.

        Args:
            name: Log file name.
            record: The record.
        """
        with (self.run_dir / name).open("a") as handle:
            handle.write(json.dumps(record) + "\n")

    def save_checkpoint(self) -> Path:
        """Write the full training state atomically.

        Returns:
            The checkpoint's path.
        """
        state = {
            "policy": self.policy.snapshot(),
            "optimizer": self.updater.optimizer_state(),
            "iteration": self.iteration,
            "global_step": self.global_step,
            "rng": self.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
        }
        temporary = self.checkpoint_path.with_suffix(".tmp")
        torch.save(state, temporary)
        os.replace(temporary, self.checkpoint_path)
        return self.checkpoint_path

    def _restore(self, state: dict[str, Any]) -> None:
        """Load training state written by `save_checkpoint`.

        Args:
            state: The checkpoint's contents.
        """
        self.policy.load_state_dict(state["policy"]["weights"])
        self.updater.optimizer.load_state_dict(state["optimizer"])
        self.iteration = state["iteration"]
        self.global_step = state["global_step"]
        self.rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        for name in ("metrics.jsonl", "eval.jsonl"):
            _drop_records_after(self.run_dir / name, self.iteration)


def _close_log(handler: logging.Handler) -> None:
    """Stop copying log records and warnings to a run's `train.log`.

    Args:
        handler: The handler `Trainer._open_log` returned.
    """
    logging.getLogger().removeHandler(handler)
    handler.close()
    logging.captureWarnings(False)


def _drop_records_after(path: Path, iteration: int) -> None:
    """Remove log lines written after a checkpoint, before resuming from it.

    A run that stops between checkpoints has logged iterations it will train
    again on resume; keeping them would list those iterations twice.

    Args:
        path: A JSON-lines log whose records carry an `iteration`.
        iteration: The checkpoint's iteration; later records are dropped.
    """
    if not path.exists():
        return
    lines = path.read_text().splitlines()
    kept = [line for line in lines if json.loads(line)["iteration"] <= iteration]
    if len(kept) != len(lines):
        path.write_text("".join(line + "\n" for line in kept))


def apply_overrides(run_dir: Path, overrides: dict[str, Any]) -> TrainingConfig:
    """Change a run's settings and save them back to its `config.json`.

    Args:
        run_dir: The run's directory.
        overrides: Settings to change; empty leaves the file untouched.

    Returns:
        The run's configuration with the overrides applied.
    """
    config = TrainingConfig.load(run_dir / "config.json")
    if overrides:
        config = config.with_overrides(overrides)
        config.save(run_dir / "config.json")
    return config


def fork_run(source: Path, destination: Path) -> Path:
    """Copy a run so it can continue under new settings, leaving it untouched.

    The copy holds the source's checkpoint, league, logs and TensorBoard
    files, so resuming it continues from the source's last checkpoint. Its
    league snapshots are found in its own directory, so the two runs never
    share files afterwards. `metadata.json` records the parent run and the
    iteration the fork starts from.

    Args:
        source: The run to copy; it must have a checkpoint.
        destination: The new run directory; it must not exist yet.

    Returns:
        `destination`.

    Raises:
        FileNotFoundError: If `source` has no checkpoint.
        FileExistsError: If `destination` already exists.
    """
    checkpoint = source / "checkpoints" / CHECKPOINT_NAME
    if not checkpoint.is_file():
        raise FileNotFoundError(f"No checkpoint to fork from: {checkpoint}")
    if destination.exists():
        raise FileExistsError(f"Fork destination already exists: {destination}")
    shutil.copytree(source, destination)
    _record_parent(destination, source, checkpoint)
    return destination


def _record_parent(run_dir: Path, parent: Path, checkpoint: Path) -> None:
    """Note in a forked run's metadata where and when it branched off.

    Args:
        run_dir: The forked run's directory.
        parent: The run it was copied from.
        checkpoint: The parent's checkpoint the fork resumes from.
    """
    path = run_dir / "metadata.json"
    metadata = json.loads(path.read_text()) if path.exists() else {}
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    metadata["forked_from"] = {
        "run": str(parent),
        "iteration": state["iteration"],
        "global_step": state["global_step"],
        "forked": datetime.now(UTC).isoformat(),
    }
    path.write_text(json.dumps(metadata, indent=2) + "\n")


def run_metadata(config: TrainingConfig) -> dict[str, Any]:
    """Describe the code and machine a run started on, for reproducibility.

    Args:
        config: The run's configuration.

    Returns:
        Git commit and dirty flag, versions, platform, cores and start time.
    """
    return {
        "started": datetime.now(UTC).isoformat(),
        "git_commit": _git(["rev-parse", "HEAD"]),
        "git_dirty": bool(_git(["status", "--porcelain"])),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "seed": config.seed,
    }


def _check_references(paths: tuple[str, ...]) -> None:
    """Ensure every reference policy file exists.

    Args:
        paths: Configured `eval_references`.

    Raises:
        FileNotFoundError: Naming the first missing file.
    """
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(f"eval_references file not found: {path}")


def _git(arguments: list[str]) -> str:
    """Run a git command, returning its output or `"unknown"` on failure.

    Args:
        arguments: Arguments after `git`.

    Returns:
        The stripped output, or `"unknown"`.
    """
    try:
        result = subprocess.run(
            ["git", *arguments], capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip()
