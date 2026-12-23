"""Tests for 32D Geometry-Invariant Transfer Learning (3x3 -> 5x3) and Determinism."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from controllers.dqn import DQNController
from controllers.q_learning import QLearningController
from env.sumo_env import SumoIntersectionEnv


def test_unified_32d_observation_across_topologies():
    """Verify both 3x3 and 5x3 SumoIntersectionEnv emit exact 32D observations."""
    for topo in ("3x3", "5x3"):
        env = SumoIntersectionEnv(
            topology=topo,
            use_gui=False,
            use_libsumo=True,
            sim_max_time=30,
            seed=42,
            signal_mode="split",
        )
        try:
            obs, info = env.reset(seed=42)
            assert obs.shape == (32,)
            assert np.all(obs >= 0.0) and np.all(obs <= 1.0)
            assert np.allclose(obs[24:28], [1.0, 0.0, 0.0, 0.0])
            obs2, _r, _t, _tr, info2 = env.step(0)
            assert obs2.shape == (32,)
            assert info2["collisions"] == 0
            assert info2["teleports"] == 0
        finally:
            env.close()


@pytest.mark.parametrize("signal_mode", ["split", "symmetric"])
def test_q_learning_transfer_3x3_to_5x3_zeroshot_and_finetune(tmp_path, signal_mode: str):
    """Verify Q-table trained on 3x3 loads cleanly into 5x3 for Zero-Shot and Fine-Tuning."""
    ql_3x3 = QLearningController(topology="3x3", signal_mode=signal_mode, seed=42)
    assert sum(ql_3x3.phase_lane_counts) == 8
    ql_3x3.q_table[5, 1] = -3.25
    ql_3x3.visit_counts[5, 1] = 12
    ckpt = str(tmp_path / f"q_3x3_{signal_mode}.npz")
    ql_3x3.save(ckpt)

    # Zero-Shot on 5x3 preserves 5x3 lane counts (12 controlled lanes) while loading 3x3 Q-table
    ql_zs = QLearningController(topology="5x3", signal_mode=signal_mode, training=False, seed=42)
    ql_zs.load_pretrained(ckpt, training=False)
    assert ql_zs.topology == "5x3"
    assert sum(ql_zs.phase_lane_counts) == 12
    assert np.isclose(ql_zs.q_table[5, 1], -3.25)
    assert ql_zs.visit_counts[5, 1] == 12
    assert ql_zs.training is False

    # Fine-Tune on 5x3 resets epsilon cleanly
    ql_ft = QLearningController(topology="5x3", signal_mode=signal_mode, training=True, seed=42)
    ql_ft.load_pretrained(ckpt, training=True, epsilon=0.30)
    assert ql_ft.topology == "5x3"
    assert np.isclose(ql_ft.epsilon, 0.30)
    assert ql_ft.training is True

    # Verify normalized load_bin invariance (thresholds: <=3.0 -> 0, <=8.0 -> 1, >8.0 -> 2)
    assert ql_3x3._bin_load(8 * 2.0, n_controlled_lanes=8) == ql_ft._bin_load(12 * 2.0, n_controlled_lanes=12) == 0
    assert ql_3x3._bin_load(8 * 5.0, n_controlled_lanes=8) == ql_ft._bin_load(12 * 5.0, n_controlled_lanes=12) == 1
    assert ql_3x3._bin_load(8 * 15.0, n_controlled_lanes=8) == ql_ft._bin_load(12 * 15.0, n_controlled_lanes=12) == 2


@pytest.mark.parametrize("signal_mode", ["split", "symmetric"])
def test_dqn_transfer_3x3_to_5x3_zeroshot_and_finetune(tmp_path, signal_mode: str):
    """Verify QNetwork(32, 4) trained on 3x3 loads 100% weights into 5x3 (Zero-Shot & Fine-Tune)."""
    dqn_3x3 = DQNController(obs_dim=32, topology="3x3", signal_mode=signal_mode, lr=2e-4, seed=42)
    ckpt = str(tmp_path / f"dqn_3x3_{signal_mode}.pt")
    dqn_3x3.save(ckpt)

    test_obs = np.linspace(0.0, 0.5, 32, dtype=np.float32)
    with torch.no_grad():
        q_3x3 = dqn_3x3.policy_net(torch.as_tensor(test_obs).unsqueeze(0))

    # Zero-Shot on 5x3 loads 100% of learned weights identically while adapting non-persistent lane_scales
    dqn_zs = DQNController(obs_dim=32, topology="5x3", signal_mode=signal_mode, training=False, seed=42)
    dqn_zs.load_pretrained(ckpt, training=False, reset_optimizer=True, finetune_lr=5e-5, epsilon=0.0)
    assert dqn_zs.topology == "5x3"
    assert dqn_zs.training is False
    for k, v in dqn_3x3.policy_net.state_dict().items():
        assert torch.allclose(v, dqn_zs.policy_net.state_dict()[k], atol=1e-6)
    with torch.no_grad():
        q_zs = dqn_zs.policy_net(torch.as_tensor(test_obs).unsqueeze(0))
    assert q_zs.shape == (1, 4) and torch.all(torch.isfinite(q_zs))
    # Restoring source topology reproduces exact 3x3 Q-values bit-for-bit
    dqn_zs.policy_net.set_topology("3x3")
    with torch.no_grad():
        q_zs_3x3 = dqn_zs.policy_net(torch.as_tensor(test_obs).unsqueeze(0))
    assert torch.allclose(q_3x3, q_zs_3x3, atol=1e-6)

    # Fine-Tune on 5x3 resets optimizer with lower lr and exploration epsilon=0.35
    dqn_ft = DQNController(obs_dim=32, topology="5x3", signal_mode=signal_mode, training=True, seed=42)
    dqn_ft.load_pretrained(ckpt, training=True, reset_optimizer=True, finetune_lr=5e-5, epsilon=0.35)
    assert dqn_ft.topology == "5x3"
    assert np.isclose(dqn_ft.lr, 5e-5)
    assert np.isclose(dqn_ft.epsilon, 0.35)
    assert dqn_ft.total_steps == 0
    assert dqn_ft.optimizer.param_groups[0]["lr"] == pytest.approx(5e-5)
