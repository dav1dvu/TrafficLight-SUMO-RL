"""Unit and Integration Tests for Core Traffic Signal Controllers (3x3 & 5x3 / 32D).

Verifies:
  1. All 4 controllers (Fixed-Time Webster, Max-Pressure Varaiya, Tabular Q-Learning 648x4,
     MLP DQN 32->128->64->4) use obs_dim=32 and return valid actions in [0, 1, 2, 3].
  2. Mandatory operational constraint: min_green=15.0s and yellow=3.0s enforced.
  3. Honest EarlyStoppingMonitor independent of Fixed-Time baseline.
  4. Checkpoint save/load roundtrips across split and symmetric modes.
  5. 100-step integration rollouts on SumoIntersectionEnv (0 collisions, 0 teleports).
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from controllers.base_controller import BaseTrafficController
from controllers.dqn import DQNController, QNetwork, ReplayBuffer
from controllers.fixed_time import FixedTimeController
from controllers.max_pressure import MaxPressureController
from controllers.q_learning import QLearningController
from env.sumo_env import SumoIntersectionEnv
from experiments.train_agents import (
    EarlyStoppingMonitor,
    _bellman_update_q_table,
    _build_balanced_cycle_schedule,
    _is_better_checkpoint,
    _is_fatal_early_stop,
    _pack_worker_batches,
    _rollout_dqn_batch_worker,
    compute_unified_semi_mdp_reward,
    measure_fixed_time_baseline,
)


@pytest.fixture
def dummy_obs() -> np.ndarray:
    rng = np.random.default_rng(42)
    obs = rng.uniform(0.0, 0.5, size=(32,)).astype(np.float32)
    obs[24:28] = [1.0, 0.0, 0.0, 0.0]
    obs[28:31] = [0.70, 0.25, 0.05]
    obs[31] = 0.25
    return obs


@pytest.fixture
def dummy_info() -> dict:
    return {
        "step_time": 25.0,
        "step_yellow_time_s": 0.0,
        "current_action": 0,
        "current_phase_name": "NORTH_ALL",
        "total_queue": 20,
        "total_queue_pcu": 10.5,
    }


@pytest.mark.parametrize("signal_mode", ["split", "symmetric"])
def test_controllers_initialization_and_actions(dummy_obs, dummy_info, signal_mode):
    controllers = [
        FixedTimeController(signal_mode=signal_mode),
        MaxPressureController(signal_mode=signal_mode),
        QLearningController(signal_mode=signal_mode, training=False, seed=42),
        DQNController(signal_mode=signal_mode, training=False, seed=42),
    ]
    for ctrl in controllers:
        assert ctrl.obs_dim == 32
        assert ctrl.signal_mode == signal_mode
        ctrl.reset()
        action = ctrl.act(dummy_obs, dummy_info)
        assert isinstance(action, (int, np.integer))
        assert action in [0, 1, 2, 3]


def test_fixed_time_webster_default_durations():
    ctrl = FixedTimeController()
    assert ctrl.obs_dim == 32
    assert ctrl.signal_mode == "split"
    assert ctrl.traffic_regime == "normal"
    assert ctrl.webster_plan is not None
    assert ctrl.phase_durations == {0: 24.0, 1: 45.0, 2: 24.0, 3: 45.0}
    assert FixedTimeController(signal_mode="symmetric", traffic_regime="normal").phase_durations == {
        0: 34.0, 1: 22.0, 2: 15.0, 3: 61.0,
    }
    assert FixedTimeController(signal_mode="symmetric_4phase", traffic_regime="peak").phase_durations == {
        0: 35.0, 1: 23.0, 2: 15.0, 3: 65.0,
    }


def test_fixed_time_phase_progression_and_yellow_subtraction():
    ctrl = FixedTimeController(phase_durations={0: 18.0, 1: 18.0, 2: 18.0, 3: 18.0}, default_delta_time=5.0)
    ctrl.reset()
    zero_obs = np.zeros(32, dtype=np.float32)
    assert ctrl.act(zero_obs, info={"step_time": 0.0, "step_yellow_time_s": 0.0}) == 0
    assert ctrl.act(zero_obs, info={"step_time": 18.0, "step_yellow_time_s": 3.0}) == 0
    assert ctrl.act(zero_obs, info={"step_time": 23.0, "step_yellow_time_s": 0.0}) == 1


def test_max_pressure_pure_varaiya_and_min_green():
    rtor_lanes = {"N2J0_0", "S2J0_0", "E2J0_0", "W2J0_0"}
    for mode in ("split", "symmetric"):
        ctrl = MaxPressureController(signal_mode=mode)
        assert ctrl.min_green == 15.0
        assert ctrl.hysteresis == 0.0
        assert not hasattr(ctrl, "lane_norm_exp")
        assert not hasattr(ctrl, "max_red_time")
        assert ctrl.phase_incoming_lanes == BaseTrafficController.PHASE_TOPOLOGIES[mode]["incoming"]
        for p in range(4):
            assert rtor_lanes.isdisjoint(ctrl.phase_incoming_lanes[p])

    ctrl = MaxPressureController(signal_mode="split", min_green=15.0)
    ctrl.reset()
    obs_east = np.zeros(32, dtype=np.float32)
    obs_east[24] = 1.0  # current phase 0
    obs_east[7] = 0.65  # E_S halting PCU/lane
    obs_east[8] = 0.65  # E_L halting PCU/lane
    # Under min_green=15s -> hold 0
    assert ctrl.act(obs_east, {"step_time": 0.0}) == 0
    assert ctrl.act(obs_east, {"step_time": 5.0}) == 0
    assert ctrl.act(obs_east, {"step_time": 15.0, "step_yellow_time_s": 3.0}) == 0
    # After 17s green -> switch to phase 1 (EAST_ALL)
    assert ctrl.act(obs_east, {"step_time": 20.0, "step_yellow_time_s": 0.0}) == 1


def test_max_pressure_total_pcu_varaiya_pressure():
    ctrl = MaxPressureController(signal_mode="symmetric", topology="5x3")
    in_pcu = {lane: 0.0 for lane in SumoIntersectionEnv.INCOMING_LANES}
    for lane in ["N2J0_1", "N2J0_2", "N2J0_3", "S2J0_1", "S2J0_2", "S2J0_3"]:
        in_pcu[lane] = 2.0  # 6 lanes * 2.0 = 12.0 total PCU
    for lane in ["E2J0_1", "W2J0_1"]:
        in_pcu[lane] = 3.0  # 2 lanes * 3.0 = 6.0 total PCU
    out_pcu = {lane: 0.0 for lane in SumoIntersectionEnv.OUTGOING_LANES}
    assert np.isclose(ctrl.compute_phase_pressure(0, in_pcu, out_pcu, 1.0), 12.0)
    assert np.isclose(ctrl.compute_phase_pressure(2, in_pcu, out_pcu, 1.0), 6.0)


def test_q_learning_648x4_discretization_and_bellman_update(dummy_obs, dummy_info):
    ctrl = QLearningController(learning_rate=0.2, discount_factor=0.96, epsilon=0.5, seed=42, signal_mode="split")
    ctrl.reset()
    assert ctrl.NUM_STATES == 648
    assert ctrl.q_table.shape == (648, 4)
    assert ctrl.visit_counts.shape == (648, 4)
    assert not hasattr(ctrl, "max_red_time")
    assert not hasattr(ctrl, "switch_penalty")

    s = ctrl.discretize_state(dummy_obs, dummy_info)
    assert 0 <= s < 648

    # Check duration bin split (<=30s vs >30s)
    obs_short = np.zeros(32, dtype=np.float32); obs_short[24] = 1.0; obs_short[31] = 20.0 / 120.0
    obs_long = obs_short.copy(); obs_long[31] = 45.0 / 120.0
    assert ctrl.discretize_state(obs_short) != ctrl.discretize_state(obs_long)

    # Check min_green=15s enforcement
    obs_early = np.zeros(32, dtype=np.float32); obs_early[24] = 1.0; obs_early[31] = 5.0 / 120.0
    ctrl.q_table[ctrl.discretize_state(obs_early), 2] = 999.0
    ctrl.training = False
    assert ctrl.act(obs_early) == 0
    obs_ready = obs_early.copy(); obs_ready[31] = 20.0 / 120.0
    assert ctrl.act(obs_ready) == 2

    # Check standard Bellman update (no switch_penalty)
    ctrl.training = True
    next_obs = obs_ready.copy(); next_obs[24] = 0.0; next_obs[26] = 1.0
    res = ctrl.update(obs_ready, action=2, reward=-5.0, next_obs=next_obs, done=False)
    assert res is not None
    assert res["action"] == 2
    assert np.isclose(res["gamma_eff"], 0.96 ** (18.0 / 5.0), atol=1e-5)
    assert ctrl.visit_counts[res["state"], 2] == 1
    assert ctrl.q_table[res["state"], 2] != 0.0


def test_q_learning_excludes_rtor_movements():
    for mode in ("split", "symmetric"):
        obs_rtor = np.zeros(32, dtype=np.float32)
        obs_rtor[24] = 1.0
        for idx in (0, 3, 6, 9):
            obs_rtor[idx] = 0.9
        demands = BaseTrafficController.extract_phase_demands_32d(obs_rtor, mode, "5x3", per_lane=True)
        assert all(d == 0.0 for d in demands)


def test_dqn_mlp_architecture_and_learning_step(dummy_obs):
    net = QNetwork(obs_dim=32, action_dim=4)
    linears = [m for m in net.net if isinstance(m, torch.nn.Linear)]
    assert [(m.in_features, m.out_features) for m in linears] == [(32, 128), (128, 64), (64, 4)]

    ctrl = DQNController(
        obs_dim=32,
        action_dim=4,
        lr=5e-4,
        batch_size=4,
        buffer_capacity=100,
        target_update_freq=5,
        training=True,
        seed=42,
    )
    ctrl.reset()
    assert not hasattr(ctrl, "max_red_time")
    assert not hasattr(ctrl, "switch_penalty")

    update_res = None
    for i in range(10):
        next_obs = np.clip(dummy_obs + 0.01 * i, 0.0, 1.0)
        res = ctrl.update(obs=dummy_obs, action=i % 4, reward=-1.0, next_obs=next_obs, done=False)
        if res is not None:
            update_res = res

    assert update_res is not None
    assert "loss" in update_res and np.isfinite(update_res["loss"])
    assert update_res["step"] >= 1


def test_dqn_min_green_enforcement():
    ctrl = DQNController(obs_dim=32, training=False, seed=42)
    ctrl.reset()
    obs = np.zeros(32, dtype=np.float32)
    obs[25] = 1.0  # current phase 1
    obs[31] = 10.0 / 120.0  # < 15s
    assert ctrl.act(obs) == 1


def test_replay_buffer_vectorized_ring_and_sample():
    buf = ReplayBuffer(capacity=4, obs_dim=32, seed=42)
    for i in range(6):
        o = np.full((32,), float(i), dtype=np.float32)
        no = np.full((32,), float(i + 1), dtype=np.float32)
        buf.push(o, i % 4, -float(i), no, done=(i == 5), gamma_eff=0.95)
    assert len(buf) == 4
    obs_t, act_t, rew_t, next_obs_t, done_t, gamma_t = buf.sample(3, torch.device("cpu"))
    assert obs_t.shape == (3, 32)
    assert act_t.shape == (3,)
    assert rew_t.shape == (3,)
    assert next_obs_t.shape == (3, 32)
    assert done_t.shape == (3,)
    assert gamma_t.shape == (3,)


def test_early_stopping_monitor_independent_of_fixed_time():
    mon_nan = EarlyStoppingMonitor()
    dec, _ = mon_nan.step(1, 0.9, {"mean_wait": 40.0, "mean_thru": 7100.0}, has_nan=True)
    assert dec == "EARLY_STOP_BAD"

    mon_col = EarlyStoppingMonitor()
    dec, _ = mon_col.step(1, 0.9, {"mean_wait": 40.0, "mean_thru": 7100.0, "collisions": 1})
    assert dec == "EARLY_STOP_BAD"

    mon_conv = EarlyStoppingMonitor(
        warmup_cycles=2,
        patience_converged=3,
        min_delta=1.5,
        min_epsilon_for_stop=0.15,
    )
    assert mon_conv.step(1, 0.50, {"mean_wait": 200.0, "mean_thru": 6000.0})[0] == "CONTINUE"
    assert mon_conv.step(2, 0.10, {"mean_wait": 180.0, "mean_thru": 6000.0})[0] == "CONTINUE"
    assert mon_conv.step(3, 0.10, {"mean_wait": 179.5, "mean_thru": 6000.0})[0] == "CONTINUE"
    assert mon_conv.step(4, 0.10, {"mean_wait": 179.2, "mean_thru": 6000.0})[0] == "CONTINUE"
    dec, reason = mon_conv.step(5, 0.10, {"mean_wait": 179.0, "mean_thru": 6000.0})
    assert dec == "EARLY_STOP_CONVERGED"
    assert "plateaued" in reason

    cand_better = {"mean_wait": 45.0, "collisions": 0, "teleports": 0, "has_nan": False}
    cand_worse = {"mean_wait": 50.0, "collisions": 0, "teleports": 0, "has_nan": False}
    assert _is_better_checkpoint(cand_better, cand_worse) is True
    assert _is_better_checkpoint(cand_worse, cand_better) is False


def test_compute_unified_reward_no_switch_penalty():
    info = {"step_discounted_reward": -12.5}
    r_stay = compute_unified_semi_mdp_reward(info, action=0, prev_phase=0, reward_scale=0.1)
    r_sw = compute_unified_semi_mdp_reward(info, action=2, prev_phase=0, reward_scale=0.1)
    assert np.isclose(r_stay, -1.25)
    assert np.isclose(r_sw, -1.25)


@pytest.mark.parametrize("signal_mode", ["split", "symmetric"])
def test_save_and_load_controllers(tmp_path, dummy_obs, signal_mode):
    ft_ctrl = FixedTimeController(signal_mode=signal_mode, phase_durations={0: 35.0, 1: 15.0, 2: 20.0, 3: 20.0})
    ft_file = str(tmp_path / f"fixed_time_{signal_mode}.json")
    ft_ctrl.save(ft_file)
    ft_loaded = FixedTimeController()
    ft_loaded.load(ft_file)
    assert ft_loaded.obs_dim == 32 and ft_loaded.signal_mode == signal_mode

    mp_ctrl = MaxPressureController(signal_mode=signal_mode, min_green=15.0)
    mp_file = str(tmp_path / f"max_pressure_{signal_mode}.json")
    mp_ctrl.save(mp_file)
    mp_loaded = MaxPressureController()
    mp_loaded.load(mp_file)
    assert mp_loaded.obs_dim == 32 and mp_loaded.signal_mode == signal_mode

    ql_ctrl = QLearningController(signal_mode=signal_mode, learning_rate=0.2, epsilon=0.42, seed=42)
    ql_ctrl.q_table[10, 3] = 42.5
    ql_ctrl.visit_counts[10, 3] = 7
    ql_file = str(tmp_path / f"q_table_{signal_mode}.npz")
    ql_ctrl.save(ql_file)
    ql_loaded = QLearningController()
    ql_loaded.load(ql_file)
    assert ql_loaded.q_table.shape == (648, 4)
    assert np.isclose(ql_loaded.q_table[10, 3], 42.5)
    assert ql_loaded.visit_counts[10, 3] == 7

    dqn_ctrl = DQNController(obs_dim=32, signal_mode=signal_mode, lr=2e-3, epsilon=0.33, seed=42)
    dqn_file = str(tmp_path / f"dqn_checkpoint_{signal_mode}.pt")
    dqn_ctrl.save(dqn_file)
    dqn_loaded = DQNController(obs_dim=32, lr=1e-3)
    dqn_loaded.load(dqn_file)
    assert np.isclose(dqn_loaded.epsilon, 0.33)
    with torch.no_grad():
        t_obs = torch.as_tensor(dummy_obs, dtype=torch.float32).unsqueeze(0)
        assert torch.allclose(dqn_ctrl.policy_net(t_obs), dqn_loaded.policy_net(t_obs), atol=1e-6)


@pytest.mark.parametrize(
    "controller_class,kwargs,signal_mode",
    [
        (FixedTimeController, {"signal_mode": "split", "traffic_regime": "normal"}, "split"),
        (FixedTimeController, {"signal_mode": "symmetric", "traffic_regime": "normal"}, "symmetric"),
        (MaxPressureController, {"signal_mode": "split", "min_green": 15.0}, "split"),
        (MaxPressureController, {"signal_mode": "symmetric", "min_green": 15.0}, "symmetric"),
        (QLearningController, {"signal_mode": "split", "training": True, "seed": 42}, "split"),
        (QLearningController, {"signal_mode": "symmetric", "training": True, "seed": 42}, "symmetric"),
        (DQNController, {"signal_mode": "split", "training": True, "batch_size": 16, "seed": 42}, "split"),
        (DQNController, {"signal_mode": "symmetric", "training": True, "batch_size": 16, "seed": 42}, "symmetric"),
    ],
)
def test_controller_100_steps_in_sumo_env(controller_class, kwargs, signal_mode):
    env = SumoIntersectionEnv(
        net_file="net/5x3/intersection_5x3.net.xml",
        route_file="scenarios/5x3/scenario_normal.rou.xml",
        add_file="net/mixed_vehicles.add.xml",
        use_gui=False,
        use_libsumo=True,
        sim_max_time=3600,
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        lateral_resolution=0.8,
        seed=42,
        signal_mode=signal_mode,
    )
    try:
        controller = controller_class(**kwargs)
        obs, info = env.reset(seed=42)
        controller.reset()
        step_count = 0
        for _ in range(100):
            action = controller.act(obs, info)
            assert action in [0, 1, 2, 3]
            next_obs, reward, terminated, truncated, info = env.step(action)
            assert next_obs.shape == (32,)
            assert np.all(next_obs >= 0.0) and np.all(next_obs <= 1.0)
            controller.update(obs, action, reward, next_obs, terminated or truncated, info)
            obs = next_obs
            step_count += 1
            if terminated or truncated:
                break
        assert step_count == 100
        assert info["collisions"] == 0
        assert info["teleports"] == 0
    finally:
        env.close()


def test_bellman_multi_sweep_propagates_and_preserves_visits():
    ctrl = QLearningController(learning_rate=0.5, min_learning_rate=0.1, lr_decay_rate=0.0, discount_factor=0.90)
    transitions = [
        (0, 1, -1.0, 2, False, 0.90),
        (2, 0, -2.0, 3, False, 0.90),
        (3, 0, -4.0, 3, False, 0.90),
    ]
    _bellman_update_q_table(ctrl, transitions, update_visits=True)
    assert ctrl.visit_counts[0, 1] == 1
    q0_after_one = float(ctrl.q_table[0, 1])
    for _ in range(180):
        _bellman_update_q_table(ctrl, transitions, update_visits=False, alpha_cap=0.5)
    assert ctrl.visit_counts[0, 1] == 1
    assert float(ctrl.q_table[0, 1]) < q0_after_one
    assert np.isclose(float(ctrl.q_table[0, 1]), -35.2, atol=1.5)


def test_measure_fixed_time_baseline_slices_superset_cache(tmp_path):
    cache_file = tmp_path / "fixed_time_val_baseline_split.json"
    superset_payload = {
        "signal_mode": "split",
        "sim_max_time": 3600,
        "scenarios": ["normal", "peak"],
        "validation_seeds": [9001, 9002],
        "mean_system_avg_wait_s": 367.0,
        "mean_throughput_veh_h": 8500.0,
        "runs": [
            {"scenario": "normal", "seed": 9001, "system_avg_wait_s": 200.0, "throughput_veh_h": 7000.0},
            {"scenario": "normal", "seed": 9002, "system_avg_wait_s": 190.0, "throughput_veh_h": 6900.0},
            {"scenario": "peak", "seed": 9001, "system_avg_wait_s": 530.0, "throughput_veh_h": 10050.0},
            {"scenario": "peak", "seed": 9002, "system_avg_wait_s": 548.0, "throughput_veh_h": 10050.0},
        ],
    }
    cache_file.write_text(json.dumps(superset_payload), encoding="utf-8")
    res = measure_fixed_time_baseline(
        signal_mode="split",
        scenarios=["normal"],
        sim_max_time=3600,
        baseline_cache_path=str(cache_file),
    )
    assert res["scenarios"] == ["normal"]
    assert np.isclose(res["mean_system_avg_wait_s"], 195.0)
    assert np.isclose(res["mean_throughput_veh_h"], 6950.0)


def test_rollout_dqn_batch_worker_semi_mdp_and_balanced_schedule(monkeypatch):
    import experiments.train_agents as ta

    ep_count, schedule = _build_balanced_cycle_schedule(["normal", "peak"], workers=4)
    assert ep_count == 6 and schedule == ["normal", "peak"] * 3
    batches = _pack_worker_batches([{"scenario": s, "seed": i} for i, s in enumerate(schedule)], workers=4)
    assert sorted(len(b) for b in batches) == [1, 1, 1, 3]

    obs0 = np.zeros(32, dtype=np.float32); obs0[24] = 1.0
    obs1 = np.zeros(32, dtype=np.float32); obs1[24] = 1.0
    obs2 = np.zeros(32, dtype=np.float32); obs2[25] = 1.0

    class _FakeEnv:
        def __init__(self, **kwargs):
            self.sim_max_time = int(kwargs.get("sim_max_time", 3600))
            self._step = 0

        def reset(self, seed=None, options=None):
            self._step = 0
            return obs0.copy(), {"current_action": 0, "step_time": 0.0}

        def step(self, action):
            self._step += 1
            if self._step == 1:
                return obs1.copy(), -1.0, False, False, {
                    "step_time": 5.0, "step_dt_s": 5.0, "step_discounted_reward": -1.0, "total_waiting_time": 10.0,
                }
            return obs2.copy(), -2.0, True, False, {
                "step_time": 23.0, "step_dt_s": 18.0, "step_discounted_reward": -2.0, "total_waiting_time": 20.0,
                "system_avg_wait_s": 42.0, "throughput": 100, "phase_switch_count": 1, "collisions": 0, "teleports": 0,
            }

        def close(self):
            pass

    monkeypatch.setattr(ta, "SumoIntersectionEnv", _FakeEnv)
    ctrl = DQNController(obs_dim=32, action_dim=4, gamma=0.92, reward_scale=0.1, device="cpu", seed=7)
    cpu_state = {k: v.detach().cpu() for k, v in ctrl.policy_net.state_dict().items()}
    seq_actions = [0, 1]
    monkeypatch.setattr(DQNController, "act", lambda self, o, i=None: seq_actions.pop(0))

    results = _rollout_dqn_batch_worker([{
        "scenario": "normal", "seed": 101, "sim_max_time": 120, "use_libsumo": True,
        "signal_mode": "split", "route_file": "route_a.rou.xml", "policy_state_dict": cpu_state,
        "epsilon": 0.0, "gamma": 0.92, "reward_scale": 0.1, "training": True, "fast_train_mode": True,
    }])
    tr_stay, tr_switch = results[0]["transitions"]
    assert np.isclose(tr_stay[5], 0.92, atol=1e-6)
    assert np.isclose(tr_switch[5], 0.92 ** (18.0 / 5.0), atol=1e-6)
    assert np.isclose(tr_stay[2], -0.1, atol=1e-6)
    assert np.isclose(tr_switch[2], -0.2, atol=1e-6)
