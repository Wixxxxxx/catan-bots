"""Proximal Policy Optimization updates for the shared policy."""

import logging
from typing import Any

import numpy as np
import torch
from torch import nn

from catan_bots.training.config import TrainingConfig
from catan_bots.training.policy import ActorCritic
from catan_bots.training.rollout import RolloutBatch

LOGGER = logging.getLogger(__name__)


class PPOUpdater:
    """Improve the policy from a batch of its own decisions.

    Standard clipped PPO: the probability ratio between the new and old
    policy is clipped so one update cannot move the policy too far, plus a
    value-function loss and an entropy bonus that keeps exploration alive.
    Advantages are normalised per minibatch.

    Clipping only stops the objective rewarding further moves; several epochs
    of minibatch steps can still carry the policy well away from the one that
    collected the batch. With `config.target_kl` set, each minibatch first
    measures the KL divergence from that policy and the update stops, before
    taking the step, once it exceeds 1.5 times the target.

    Updates run on `config.update_device`. The network and the optimiser's
    state move there for the update and the network moves back to the CPU
    afterwards, because rollout workers and snapshots read it from the CPU.

    With `config.update_chunk_size` set, each minibatch goes through the
    network in chunks of that many samples, each with its own forward and
    backward pass, and the gradients add up before the single step.
    Advantages are normalised over the whole minibatch and each chunk's loss
    is weighted by its share of the samples, so the step is the same as
    without chunks; only peak memory falls. The graph network needs this on
    a 24 GiB Mac, where a whole 8,192-sample minibatch used about 24 GB.
    Every chunk is padded to exactly `update_chunk_size` samples (the
    padding repeats a sample with zero weight), and advantages are
    normalised on the CPU, so the device only ever sees one tensor shape.
    The Apple GPU backend compiles and keeps a graph for every new shape;
    with batch sizes that change each iteration, that cache grew by about
    110 MB per iteration until the machine ran out of memory.

    Attributes:
        policy: The network being trained.
        config: Hyperparameters.
        device: Where updates run.
        optimizer: Adam over the network's parameters.
    """

    def __init__(self, policy: ActorCritic, config: TrainingConfig) -> None:
        """Prepare the optimiser.

        Args:
            policy: The network to train.
            config: Hyperparameters.
        """
        self.policy = policy
        self.config = config
        self.device = resolve_device(config.update_device)
        self.optimizer = torch.optim.Adam(
            policy.parameters(), lr=config.learning_rate, eps=1e-5
        )

    @property
    def learning_rate(self) -> float:
        """The optimiser's current learning rate."""
        return self.optimizer.param_groups[0]["lr"]

    def set_learning_rate(self, learning_rate: float) -> None:
        """Change the optimiser's learning rate for the next update.

        Args:
            learning_rate: The new rate.
        """
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate

    def optimizer_state(self) -> dict[str, Any]:
        """Copy the optimiser's state to the CPU, for a checkpoint any machine can read.

        Returns:
            The optimiser's `state_dict`, with every tensor on the CPU.
        """
        return _to_cpu(self.optimizer.state_dict())

    def update(self, batch: RolloutBatch, rng: np.random.Generator) -> dict[str, float]:
        """Run up to the configured epochs of minibatch updates over a batch.

        Args:
            batch: The policy's recent decisions with advantages.
            rng: Shuffles minibatches.

        Returns:
            Mean policy loss, value loss, entropy, approximate KL divergence
            and clip fraction over the minibatch steps taken, plus the
            learning rate, the number of steps taken, `kl_stopped` (1.0 if
            the KL limit ended the update early, else 0.0),
            `skipped_minibatches` (minibatches whose loss was not finite,
            which are never applied) and `explained_variance` of the
            collecting policy's value predictions (see `explained_variance`).
        """
        self._move_to(self.device)
        tensors = self._tensors(batch)
        totals = dict.fromkeys(
            ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"), 0.0
        )
        steps, skipped, stopped = 0, 0, False
        self.policy.train()
        for _ in range(self.config.update_epochs):
            for indices in self._minibatches(len(batch), rng):
                finite, diagnostics = self._accumulate(
                    tensors, batch.advantages, indices
                )
                if not finite:
                    skipped += 1
                    LOGGER.warning(
                        "Skipped a minibatch of %d with a non-finite loss.",
                        len(indices),
                    )
                    continue
                if self._kl_exceeded(diagnostics["approx_kl"]):
                    stopped = True
                    break
                self._step()
                for name, value in diagnostics.items():
                    totals[name] += value
                steps += 1
            if stopped:
                break
        self.optimizer.zero_grad()
        self._move_to(torch.device("cpu"))
        self._release_device_memory()
        self.policy.eval()
        metrics = {name: value / max(steps, 1) for name, value in totals.items()}
        return {
            **metrics,
            "learning_rate": self.learning_rate,
            "minibatch_steps": float(steps),
            "kl_stopped": float(stopped),
            "skipped_minibatches": float(skipped),
            "explained_variance": explained_variance(batch.values, batch.returns),
        }

    def _move_to(self, device: torch.device) -> None:
        """Move the network, and the optimiser state it will need, to a device.

        Adam's step counters stay on the CPU, where PyTorch expects them.

        Args:
            device: Target device.
        """
        self.policy.to(device)
        for state in self.optimizer.state.values():
            for key, value in state.items():
                if key != "step" and torch.is_tensor(value):
                    state[key] = value.to(device)

    def _release_device_memory(self) -> None:
        """Return the update device's cached memory to the system.

        PyTorch keeps freed GPU memory cached for reuse. On Apple silicon
        that memory is shared with the CPU, so holding it between updates
        squeezes the rollout workers.
        """
        if self.device.type == "mps":
            torch.mps.empty_cache()
        elif self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _chunks(self, indices: np.ndarray) -> list[tuple[np.ndarray, int]]:
        """Split a minibatch into the pieces that go through the network at once.

        Args:
            indices: The minibatch's sample indices.

        Returns:
            Pieces of exactly `update_chunk_size` indices, each with how many
            of them are real: the last piece is padded by repeating its first
            index. With chunking off, the whole minibatch as one piece.
        """
        size = self.config.update_chunk_size
        if size <= 0:
            return [(indices, len(indices))]
        pieces = []
        for start in range(0, len(indices), size):
            piece = indices[start : start + size]
            real = len(piece)
            if real < size:
                piece = np.concatenate([piece, np.full(size - real, piece[0])])
            pieces.append((piece, real))
        return pieces

    def _accumulate(
        self,
        tensors: dict[str, torch.Tensor],
        advantages: np.ndarray,
        indices: np.ndarray,
    ) -> tuple[bool, dict[str, float]]:
        """Compute one minibatch's gradients, chunk by chunk, without stepping.

        Args:
            tensors: The whole batch as tensors on the update device.
            advantages: The whole batch's advantages on the CPU, for the
                minibatch's normalisation.
            indices: The minibatch's sample indices.

        Returns:
            Whether the minibatch's loss was finite, and its losses and
            diagnostics, measured before any step is taken on it. The
            gradients are left in the parameters' `.grad`; they are
            meaningless if the loss was not finite.
        """
        self.optimizer.zero_grad()
        picked = advantages[indices].astype(np.float64)
        std = picked.std(ddof=1) if len(picked) > 1 else float("nan")
        scale = (float(picked.mean()), float(std) + 1e-8)
        totals = dict.fromkeys(
            ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"), 0.0
        )
        finite = True
        for chunk, real in self._chunks(indices):
            weight = real / len(indices)
            loss, diagnostics = self._loss(tensors, chunk, real, scale)
            finite = finite and bool(torch.isfinite(loss))
            if finite:
                (weight * loss).backward()
            for name, value in diagnostics.items():
                totals[name] += weight * value
        return finite, totals

    def _kl_exceeded(self, approx_kl: float) -> bool:
        """Check a minibatch's KL divergence against the configured limit.

        Args:
            approx_kl: Approximate KL divergence from the collecting policy.

        Returns:
            True if a limit is set and `approx_kl` is above 1.5 times it.
        """
        target = self.config.target_kl
        return target > 0 and approx_kl > 1.5 * target

    def _tensors(self, batch: RolloutBatch) -> dict[str, torch.Tensor]:
        """Convert a batch's arrays to tensors on the update device.

        Args:
            batch: The batch.

        Returns:
            Tensor per field.
        """
        arrays = {
            "observations": batch.observations,
            "masks": batch.masks,
            "actions": batch.actions,
            "log_probs": batch.log_probs,
            "advantages": batch.advantages,
            "returns": batch.returns,
        }
        return {
            name: torch.from_numpy(array).to(self.device)
            for name, array in arrays.items()
        }

    def _minibatches(self, size: int, rng: np.random.Generator) -> list[np.ndarray]:
        """Shuffle sample indices into minibatches of nearly equal size.

        Batches are rarely a multiple of `minibatch_size`, because workers
        finish the games they are in. Cutting fixed-size chunks would leave a
        remainder that can be a single sample, whose advantage standard
        deviation is NaN and which turns every weight NaN. Instead the batch
        is split into `size // minibatch_size` chunks (at least one) whose
        sizes differ by at most one, so every chunk holds at least
        `minibatch_size` samples (or the whole batch, if it is smaller).

        Args:
            size: Samples in the batch.
            rng: Shuffles the order.

        Returns:
            Index arrays covering every sample exactly once.
        """
        order = rng.permutation(size)
        chunks = max(1, size // self.config.minibatch_size)
        return np.array_split(order, chunks)

    def _loss(
        self,
        tensors: dict[str, torch.Tensor],
        indices: np.ndarray,
        real: int,
        scale: tuple[float, float],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute the loss of some of a minibatch's samples with the current weights.

        Args:
            tensors: The whole batch as tensors.
            indices: The samples' indices; only the first `real` count, the
                rest are padding.
            real: How many of `indices` are real samples.
            scale: Mean and standard deviation (plus a small epsilon) of
                the whole minibatch's advantages, used to normalise them.

        Returns:
            The differentiable total loss (a mean over the real samples), and
            their mean losses and diagnostics.
        """
        weights = (torch.arange(len(indices), device=self.device) < real).float()

        def mean(values: torch.Tensor) -> torch.Tensor:
            return (values * weights).sum() / real

        index = torch.from_numpy(indices).to(self.device)
        mb = {name: tensor[index] for name, tensor in tensors.items()}
        log_probs, entropy, values = self.policy.evaluate_actions(
            mb["observations"], mb["masks"], mb["actions"]
        )
        advantages = (mb["advantages"] - scale[0]) / scale[1]
        log_ratio = log_probs - mb["log_probs"]
        ratio = log_ratio.exp()
        clip = self.config.clip_coef
        policy_loss = -mean(
            torch.min(ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages)
        )
        value_loss = 0.5 * mean((values - mb["returns"]).pow(2))
        entropy_mean = mean(entropy)
        loss = (
            policy_loss
            + self.config.value_coef * value_loss
            - self.config.entropy_coef * entropy_mean
        )
        with torch.no_grad():
            approx_kl = mean((ratio - 1) - log_ratio)
            clip_fraction = mean(((ratio - 1).abs() > clip).float())
        return loss, {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy_mean.item(),
            "approx_kl": approx_kl.item(),
            "clip_fraction": clip_fraction.item(),
        }

    def _step(self) -> None:
        """Take one clipped gradient step with the accumulated gradients."""
        nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
        self.optimizer.step()


def explained_variance(values: np.ndarray, returns: np.ndarray) -> float:
    """Measure how much of the returns' variance the value predictions explain.

    A diagnostic of the critic: 1.0 means it predicts every return exactly,
    0.0 means it does no better than predicting their mean, and negative
    values mean it does worse. A critic stuck low while the policy is still
    changing suggests the network lacks capacity or inputs.

    Args:
        values: Value predictions made while collecting, shape `(N,)`.
        returns: The returns they predict, shape `(N,)`.

    Returns:
        `1 - Var(returns - values) / Var(returns)`, or NaN if the returns
        have no variance.
    """
    variance = float(np.var(returns))
    if variance == 0.0:
        return float("nan")
    return 1.0 - float(np.var(returns - values)) / variance


def resolve_device(name: str) -> torch.device:
    """Turn an `update_device` setting into a device, checking it exists.

    Args:
        name: `"cpu"`, `"mps"`, `"cuda"` or `"auto"`.

    Returns:
        The device. `"auto"` picks CUDA, then MPS, then the CPU.

    Raises:
        ValueError: If the named accelerator is not available here.
    """
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if name == "auto":
        return torch.device(next(d for d in ("cuda", "mps", "cpu") if available[d]))
    if not available.get(name, False):
        raise ValueError(f"update_device {name!r} is not available on this machine.")
    return torch.device(name)


def _to_cpu(value: Any) -> Any:
    """Copy every tensor inside nested dicts and lists to the CPU.

    Args:
        value: A tensor, or a dict or list that may hold tensors.

    Returns:
        The same structure with CPU tensors.
    """
    if torch.is_tensor(value):
        return value.cpu()
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    return value
