"""Tests for the experiment-only oracle features and input-layer surgery."""

import numpy as np
import pytest
import torch
from catanatron.models.enums import RESOURCES
from catanatron.state_functions import player_key

from catan_bots.envs import CatanAECEnv
from catan_bots.envs.oracle import RESOURCE_CAP, OracleHandEncoder
from catan_bots.observation import ObservationBuilder
from catan_bots.training.agents import fit_observation
from catan_bots.training.config import TrainingConfig
from catan_bots.training.policy import MlpActorCritic
from catan_bots.training.ppo import PPOUpdater
from catan_bots.training.surgery import widen_checkpoint_state, widen_snapshot


def play_and_observe(
    environment: CatanAECEnv, seed: int, steps: int
) -> list[tuple[str, np.ndarray]]:
    """Play random legal moves and record each decider's observation vector.

    Args:
        environment: The environment to play in.
        seed: Seeds the game and the move choices.
        steps: Moves to play, at most.

    Returns:
        The deciding agent and its observation vector before each move.
    """
    rng = np.random.default_rng(seed)
    environment.reset(seed=seed)
    seen = []
    for _ in range(steps):
        agent = environment.agent_selection
        if environment.terminations[agent] or environment.truncations[agent]:
            break
        observation = environment.observe(agent)
        seen.append((agent, observation["observation"]))
        mask = observation["action_mask"]
        environment.step(int(rng.choice(np.flatnonzero(mask))))
    return seen


def test_oracle_appends_features_after_the_regular_encoding() -> None:
    """The oracle environment's vectors start with the regular encoding."""
    plain, oracle = CatanAECEnv(), CatanAECEnv(oracle_hands=True)
    assert oracle.observation_size == plain.observation_size + OracleHandEncoder.size
    assert oracle.observation_space("player_0")["observation"].shape == (
        oracle.observation_size,
    )
    for (_, a), (_, b) in zip(
        play_and_observe(plain, 3, 400), play_and_observe(oracle, 3, 400)
    ):
        assert len(b) == oracle.observation_size
        np.testing.assert_array_equal(a, b[: plain.observation_size])


def test_oracle_features_are_the_opponents_true_hands() -> None:
    """Each block holds one opponent's hand, ordered by seat offset."""
    environment = CatanAECEnv(oracle_hands=True)
    rng = np.random.default_rng(5)
    environment.reset(seed=5)
    for _ in range(600):
        agent = environment.agent_selection
        if environment.terminations[agent] or environment.truncations[agent]:
            break
        observation = environment.observe(agent)
        tail = observation["observation"][environment.encoder.size :]
        state = environment.game.state
        me = environment.color_of(agent)
        for color, offset in ObservationBuilder.seat_offsets(state, me).items():
            if offset == 0:
                continue
            key = player_key(state, color)
            expected = [
                state.player_state[f"{key}_{r}_IN_HAND"] / RESOURCE_CAP
                for r in RESOURCES
            ]
            block = tail[(offset - 1) * 5 : offset * 5]
            np.testing.assert_allclose(block, expected)
        environment.step(int(rng.choice(np.flatnonzero(observation["action_mask"]))))


def test_oracle_is_off_by_default() -> None:
    """Without the flag the observation is the redacted encoding alone."""
    environment = CatanAECEnv()
    assert environment.observation_size == environment.encoder.size
    assert not TrainingConfig().oracle_hands


def test_oracle_needs_the_mlp() -> None:
    """The graph network reads fixed blocks, so it cannot take the oracle tail."""
    with pytest.raises(ValueError, match="oracle_hands"):
        TrainingConfig(oracle_hands=True, architecture="graph")


def test_fit_observation_drops_only_the_tail() -> None:
    """A network gets its own input length; a too-short vector is refused."""
    policy = MlpActorCritic(10, 4, (8,))
    vector = np.arange(15, dtype=np.float32)
    np.testing.assert_array_equal(fit_observation(vector, policy), vector[:10])
    with pytest.raises(ValueError, match="oracle_hands"):
        fit_observation(vector[:9], policy)


def test_widened_network_ignores_the_new_inputs() -> None:
    """Zero columns leave logits and values unchanged whatever the new inputs."""
    torch.manual_seed(0)
    policy = MlpActorCritic(10, 4, (8, 8))
    widened = MlpActorCritic(15, 4, (8, 8))
    widened.load_state_dict(widen_snapshot(policy.snapshot(), 15)["weights"])
    base = torch.rand(6, 10)
    full = torch.cat([base, torch.rand(6, 5)], dim=1)
    with torch.no_grad():
        for a, b in zip(policy(base), widened(full)):
            torch.testing.assert_close(a, b)


def test_widen_refuses_shrinking_and_graph_networks() -> None:
    """Only growing an MLP's input is supported."""
    snapshot = MlpActorCritic(10, 4, (8,)).snapshot()
    with pytest.raises(ValueError, match="shrink"):
        widen_snapshot(snapshot, 9)
    with pytest.raises(ValueError, match="MLP"):
        widen_snapshot({**snapshot, "architecture": "graph"}, 12)


def test_widened_checkpoint_keeps_training() -> None:
    """Widened weights and Adam state load together and accept an update."""
    torch.manual_seed(0)
    config = TrainingConfig(num_workers=1, minibatch_size=4, steps_per_iteration=8)
    policy = MlpActorCritic(10, 4, (8,))
    updater = PPOUpdater(policy, config)
    loss = policy(torch.rand(3, 10))[1].sum()
    loss.backward()
    updater.optimizer.step()
    state = {"policy": policy.snapshot(), "optimizer": updater.optimizer_state()}
    widened = widen_checkpoint_state(state, 15)
    fresh = MlpActorCritic(15, 4, (8,))
    fresh.load_state_dict(widened["policy"]["weights"])
    fresh_updater = PPOUpdater(fresh, config)
    fresh_updater.optimizer.load_state_dict(widened["optimizer"])
    fresh_updater.optimizer.zero_grad()
    fresh(torch.rand(3, 15))[1].sum().backward()
    fresh_updater.optimizer.step()
    assert all(torch.isfinite(p).all() for p in fresh.parameters())
