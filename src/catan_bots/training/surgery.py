"""Grow a trained MLP's input layer without changing how it plays.

Adding observation features (such as `oracle_hands`) would normally mean
training from scratch, because the first layer's weight matrix has one
column per input. Widening that matrix with zero columns gives a network
that computes exactly what it did before, whatever the new inputs hold, and
then learns to use them. Forking a run this way makes a fair comparison with
the unchanged parent.

Adam's moment estimates for the first layer are widened with zeros too, so
the optimiser state stays consistent with the weights.
"""

import os
from pathlib import Path
from typing import Any

import torch

from catan_bots.training.policy import MlpActorCritic

FIRST_LAYER = "torso.0.weight"


def widen_snapshot(snapshot: dict[str, Any], observation_size: int) -> dict[str, Any]:
    """Make an MLP snapshot accept a longer observation, ignoring the extra inputs.

    Args:
        snapshot: `ActorCritic.snapshot` output of an MLP.
        observation_size: The new input length; at least the current one.

    Returns:
        A new snapshot whose first layer has zero weights for the added
        inputs. The input snapshot is not modified.

    Raises:
        ValueError: If the snapshot is not an MLP or the new size is smaller.
    """
    _check_mlp(snapshot)
    _check_growth(snapshot["observation_size"], observation_size)
    weights = dict(snapshot["weights"])
    weights[FIRST_LAYER] = pad_columns(weights[FIRST_LAYER], observation_size)
    return {**snapshot, "observation_size": observation_size, "weights": weights}


def widen_checkpoint_state(
    state: dict[str, Any], observation_size: int
) -> dict[str, Any]:
    """Widen a run checkpoint's policy and its optimiser state together.

    Args:
        state: A checkpoint as written by `Trainer.save_checkpoint`.
        observation_size: The new input length; at least the current one.

    Returns:
        A new checkpoint with the policy widened by `widen_snapshot` and
        every Adam moment tensor of the first layer padded with zeros.

    Raises:
        ValueError: If the policy is not an MLP or the new size is smaller.
    """
    old_shape = tuple(state["policy"]["weights"][FIRST_LAYER].shape)
    policy = widen_snapshot(state["policy"], observation_size)
    optimizer = _widen_optimizer(state["optimizer"], old_shape, observation_size)
    return {**state, "policy": policy, "optimizer": optimizer}


def pad_columns(matrix: torch.Tensor, columns: int) -> torch.Tensor:
    """Append zero columns to a 2-D tensor.

    Args:
        matrix: Shape `(rows, current)`.
        columns: Total columns wanted; at least `current`.

    Returns:
        Shape `(rows, columns)`, equal to `matrix` in the leading columns.
    """
    padded = matrix.new_zeros(matrix.shape[0], columns)
    padded[:, : matrix.shape[1]] = matrix
    return padded


def save_atomically(state: dict[str, Any], path: Path) -> None:
    """Write a checkpoint through a temporary file, so it is never half-written.

    Args:
        state: What to save.
        path: Destination file.
    """
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def _widen_optimizer(
    optimizer: dict[str, Any], old_shape: tuple[int, ...], observation_size: int
) -> dict[str, Any]:
    """Pad the first layer's Adam moments to match its widened weights.

    The first layer is the only parameter whose shape is `old_shape`, since
    no other layer takes the observation as input.

    Args:
        optimizer: An Adam `state_dict`.
        old_shape: The first layer's weight shape before widening.
        observation_size: The new input length.

    Returns:
        A new `state_dict` with those moment tensors padded.
    """
    state = {
        index: {
            name: pad_columns(value, observation_size)
            if torch.is_tensor(value) and tuple(value.shape) == old_shape
            else value
            for name, value in entries.items()
        }
        for index, entries in optimizer["state"].items()
    }
    return {**optimizer, "state": state}


def _check_mlp(snapshot: dict[str, Any]) -> None:
    """Reject snapshots this module cannot widen.

    Args:
        snapshot: A policy snapshot.

    Raises:
        ValueError: If it is not an MLP.
    """
    architecture = snapshot.get("architecture", MlpActorCritic.architecture)
    if architecture != MlpActorCritic.architecture:
        raise ValueError(f"Only MLP inputs can be widened, not {architecture!r}.")


def _check_growth(current: int, wanted: int) -> None:
    """Reject shrinking, which would drop inputs the network relies on.

    Args:
        current: The network's input length.
        wanted: The requested input length.

    Raises:
        ValueError: If `wanted` is smaller than `current`.
    """
    if wanted < current:
        raise ValueError(
            f"Cannot shrink the input from {current} to {wanted} features."
        )
