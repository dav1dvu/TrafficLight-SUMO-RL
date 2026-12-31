"""Unit and Integration Tests for Traffic Signal Controllers (3x3 & 5x3 / 32D).

Verifies:
  1. Initialization and valid action generation in [0, 1, 2, 3] for all 4 controllers
     (FixedTime, MaxPressure, QLearning, DQN) at obs_dim=32 on 5x3 (split & symmetric).
  2. FixedTimeController 5x3 presets (split/symmetric x normal/peak), >= 15s phase hold,
     yellow-time subtraction, and info=None / missing step_time fallback.
  3. MaxPressureController 16-lane 5x3 topology (split & symmetric, excluding 4 RTOR _0 lanes),
     Advanced-MP (green=effective_pcu, red=queues_pcu), border-sink outflow, min_green=15s, and yellow subtraction.
  4. Tabular Q-Learning 32D 864-state discretization (with dur_bin from obs[31] and load_bin), bus_pcu=2.0, visit_counts masking, candidate restriction, and Semi-MDP gamma_eff.
  5. DQNController 32D input, vectorized ReplayBuffer ring/sample, gradient step, and checkpoint save/load.
  6. Two-branch EarlyStoppingMonitor (EARLY_STOP_BAD and EARLY_STOP_CONVERGED, overall + per-regime) in train_agents.py.
  7. 100-step simulation execution on 5x3 SumoIntersectionEnv for all 4 controllers (split & symmetric).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from controllers.base_controller import BaseTrafficController
from controllers.dqn import DQNController, ReplayBuffer
from controllers.fixed_time import FixedTimeController
from controllers.max_pressure import MaxPressureController
from controllers.q_learning import QLearningController
from env.sumo_env import SumoIntersectionEnv
from experiments.train_agents import (
    EarlyStoppingMonitor,
    _bellman_update_q_table,
    _build_balanced_cycle_schedule,
    _compute_eff_reward,
    _compute_q_learning_reward,
    _is_fatal_early_stop,
    _pack_worker_batches,
    _rollout_dqn_batch_worker,
    measure_fixed_time_baseline,
)


@pytest.fixture
def dummy_obs() -> np.ndarray:
    """Generate a reproducible dummy 36D movement-level + boundary-pending observation vector."""
    rng = np.random.default_rng(42)
    obs = rng.uniform(0.0, 0.5, size=(36,)).astype(np.float32)
    obs[24:28] = [1.0, 0.0, 0.0, 0.0]
    obs[28:31] = [0.70, 0.25, 0.05]
    obs[31] = 0.25
    obs[32:36] = [0.10, 0.15, 0.40, 0.35]
    return obs


@pytest.fixture
def dummy_info() -> dict:
    """Generate mock 5x3 environment telemetry with 16 incoming/outgoing lanes."""
    lane_queues = {
        "N2J0_0": 2, "N2J0_1": 3, "N2J0_2": 1, "N2J0_3": 1, "N2J0_4": 1,
        "S2J0_0": 1, "S2J0_1": 2, "S2J0_2": 0, "S2J0_3": 1, "S2J0_4": 1,
        "E2J0_0": 4, "E2J0_1": 3, "E2J0_2": 2,
        "W2J0_0": 1, "W2J0_1": 1, "W2J0_2": 1,
    }
    lane_queues_pcu = {k: float(v) * 0.525 for k, v in lane_queues.items()}
    outflow_lane_counts = {
        "J02N_0": 1, "J02N_1": 0, "J02N_2": 0, "J02N_3": 0, "J02N_4": 0,
        "J02S_0": 2, "J02S_1": 1, "J02S_2": 0, "J02S_3": 0, "J02S_4": 0,
        "J02E_0": 0, "J02E_1": 1, "J02E_2": 0,
        "J02W_0": 1, "J02W_1": 0, "J02W_2": 0,
    }
    outflow_lane_pcu = {k: float(v) * 0.525 for k, v in outflow_lane_counts.items()}
    return {
        "step_time": 25.0,
        "current_action": 0,
        "current_phase_name": "NORTH_ALL",
        "total_queue": sum(lane_queues.values()),
        "total_queue_pcu": round(sum(lane_queues_pcu.values()), 2),
        "active_motorcycles": 14,
        "active_cars": 5,
        "active_buses": 1,
        "lane_queues": lane_queues,
        "lane_queues_pcu": lane_queues_pcu,
        "outflow_lane_counts": outflow_lane_counts,
        "outflow_lane_pcu": outflow_lane_pcu,
    }


# -----------------------------------------------------------------------------
# 1. Initialization and Action Contract Tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("signal_mode", ["split", "symmetric"])
def test_controllers_initialization_and_actions(dummy_obs, dummy_info, signal_mode):
    """Verify all 4 controllers use obs_dim=36 and return valid actions in [0, 3]."""
    controllers = [
        FixedTimeController(signal_mode=signal_mode),
        MaxPressureController(signal_mode=signal_mode),
        QLearningController(signal_mode=signal_mode, training=False, seed=42),
        DQNController(signal_mode=signal_mode, training=False, seed=42),
    ]

    for ctrl in controllers:
        assert ctrl.obs_dim == 36, f"{ctrl.__class__.__name__} obs_dim must be 36"
        assert ctrl.signal_mode == signal_mode
        ctrl.reset()
        action = ctrl.act(dummy_obs, dummy_info)
        assert isinstance(action, (int, np.integer)), f"{ctrl.__class__.__name__} action is not an integer"
        assert action in [0, 1, 2, 3], f"{ctrl.__class__.__name__} returned invalid action {action}"


def test_fixed_time_webster_default_durations():
    """Verify FixedTimeController 36D defaults and 5x3 signal_mode/traffic_regime presets."""
    ctrl = FixedTimeController()
    assert ctrl.obs_dim == 36
    assert ctrl.signal_mode == "split"
    assert ctrl.traffic_regime == "normal"
    assert ctrl.phase_durations == {0: 25.0, 1: 45.0, 2: 25.0, 3: 45.0}

    assert FixedTimeController(signal_mode="split_4phase", traffic_regime="peak").phase_durations == {
        0: 30.0, 1: 50.0, 2: 30.0, 3: 50.0,
    }
    assert FixedTimeController(signal_mode="symmetric", traffic_regime="normal").phase_durations == {
        0: 25.0, 1: 25.0, 2: 15.0, 3: 45.0,
    }
    assert FixedTimeController(signal_mode="symmetric_4phase", traffic_regime="peak").phase_durations == {
        0: 30.0, 1: 30.0, 2: 20.0, 3: 60.0,
    }

    compat = FixedTimeController(green_times=[10.0, 20.0, 25.0, 30.0], min_green=15.0)
    assert compat.phase_durations == {0: 15.0, 1: 20.0, 2: 25.0, 3: 30.0}


def test_fixed_time_phase_progression_and_min_green():
    """Verify FixedTimeController cycles phases and never switches before 15s."""
    ctrl = FixedTimeController(
        phase_durations={0: 30.0, 1: 20.0, 2: 30.0, 3: 20.0},
        default_delta_time=5.0,
    )
    ctrl.reset()
    zero_obs = np.zeros(32, dtype=np.float32)

    assert ctrl.act(zero_obs, info={"step_time": 0.0}) == 0
    assert ctrl.act(zero_obs, info={"step_time": 10.0}) == 0
    assert ctrl.act(zero_obs, info={"step_time": 25.0}) == 0
    assert ctrl.act(zero_obs, info={"step_time": 30.0}) == 1
    assert ctrl.act(zero_obs, info={"step_time": 50.0}) == 2
    assert ctrl.act(zero_obs, info={"step_time": 80.0}) == 3
    assert ctrl.act(zero_obs, info={"step_time": 100.0}) == 0

    ctrl_short = FixedTimeController(phase_durations={0: 10.0, 1: 15.0, 2: 15.0, 3: 15.0})
    ctrl_short.reset()
    assert ctrl_short.act(zero_obs, info={"step_time": 0.0}) == 0
    assert ctrl_short.act(zero_obs, info={"step_time": 10.0}) == 0


def test_fixed_time_act_excludes_yellow_time_from_green_duration():
    """Verify FixedTimeController.act() subtracts step_yellow_time_s so green time is not under-counted."""
    ctrl = FixedTimeController(
        phase_durations={0: 18.0, 1: 18.0, 2: 18.0, 3: 18.0},
        default_delta_time=5.0,
    )
    ctrl.reset()
    zero_obs = np.zeros(32, dtype=np.float32)

    assert ctrl.act(zero_obs, info={"step_time": 0.0, "step_yellow_time_s": 0.0}) == 0
    assert ctrl.act(zero_obs, info={"step_time": 18.0, "step_yellow_time_s": 3.0}) == 0
    assert ctrl.act(zero_obs, info={"step_time": 23.0, "step_yellow_time_s": 0.0}) == 1
    assert ctrl.act(zero_obs, info={"step_time": 41.0, "step_yellow_time_s": 3.0}) == 1
    assert ctrl.act(zero_obs, info={"step_time": 46.0, "step_yellow_time_s": 0.0}) == 2


def test_fixed_time_act_fallback_when_info_none_or_missing_step_time():
    """Verify FixedTimeController.act() falls back to default_delta_time when info or step_time is missing."""
    ctrl = FixedTimeController(
        phase_durations={0: 20.0, 1: 20.0, 2: 20.0, 3: 20.0},
        default_delta_time=5.0,
    )
    ctrl.reset()
    zero_obs = np.zeros(32, dtype=np.float32)

    assert ctrl.act(zero_obs, None) == 0
    assert ctrl.act(zero_obs, None) == 0
    assert ctrl.act(zero_obs, None) == 0
    assert ctrl.act(zero_obs, None) == 1

    assert ctrl.act(zero_obs, {"step_yellow_time_s": 3.0}) == 1
    assert np.isclose(ctrl.time_in_phase, 2.0)


def test_fixed_time_non_multiple_durations_in_sumo_env():
    """Verify env.current_phase_time at phase transition is >= configured non-5-multiple green time."""
    durations = {0: 18.0, 1: 22.0, 2: 18.0, 3: 22.0}
    env = SumoIntersectionEnv(
        net_file="net/5x3/intersection_5x3.net.xml",
        route_file="scenarios/5x3/scenario_normal.rou.xml",
        add_file="net/mixed_vehicles.add.xml",
        use_gui=False,
        use_libsumo=True,
        sim_max_time=300,
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        lateral_resolution=0.75,
        seed=42,
        signal_mode="split",
    )
    try:
        ctrl = FixedTimeController(phase_durations=durations, default_delta_time=5.0)
        obs, info = env.reset(seed=42)
        ctrl.reset()
        transitions = 0

        for _ in range(25):
            prev_action = env.current_action
            green_held_before_act = env.current_phase_time
            action = ctrl.act(obs, info)
            if action != prev_action:
                assert green_held_before_act >= durations[prev_action], (
                    f"Phase {prev_action} switched early at {green_held_before_act}s < {durations[prev_action]}s"
                )
                transitions += 1
            obs, _r, term, trunc, info = env.step(action)
            if term or trunc:
                break

        assert transitions >= 4, f"Expected >= 4 phase transitions, got {transitions}"
    finally:
        env.close()


def test_fixed_time_save_load_and_sumo_env_dual_mode(tmp_path):
    """Verify FixedTimeController 32D save/load roundtrip and 5x3 SumoIntersectionEnv rollout."""
    ft_ctrl = FixedTimeController(signal_mode="symmetric", traffic_regime="peak")
    ft_file = str(tmp_path / "fixed_time_5x3.json")
    ft_ctrl.save(ft_file)

    ft_loaded = FixedTimeController()
    ft_loaded.load(ft_file)
    assert ft_loaded.obs_dim == 36
    assert ft_loaded.signal_mode == "symmetric"
    assert ft_loaded.traffic_regime == "peak"
    assert ft_loaded.phase_durations == {0: 30.0, 1: 30.0, 2: 20.0, 3: 60.0}

    for mode in ("split", "symmetric"):
        env = SumoIntersectionEnv(
            net_file="net/5x3/intersection_5x3.net.xml",
            route_file="scenarios/5x3/scenario_normal.rou.xml",
            add_file="net/mixed_vehicles.add.xml",
            use_gui=False,
            use_libsumo=True,
            sim_max_time=300,
            delta_time=5,
            yellow_time=3,
            min_green_time=15,
            lateral_resolution=0.75,
            seed=42,
            signal_mode=mode,
        )
        try:
            ctrl = FixedTimeController(signal_mode=mode, traffic_regime="normal")
            obs, info = env.reset(seed=42)
            ctrl.reset()
            for _ in range(25):
                action = ctrl.act(obs, info)
                assert action in (0, 1, 2, 3)
                obs, _r, term, trunc, info = env.step(action)
                assert obs.shape == (36,)
                assert info["collisions"] == 0
                assert info["teleports"] == 0
                if term or trunc:
                    break
        finally:
            env.close()


def test_max_pressure_topology_links():
    """Verify MaxPressureController 5x3 16-lane topology for split & symmetric, excluding 4 RTOR _0 lanes."""
    rtor_lanes = {"N2J0_0", "S2J0_0", "E2J0_0", "W2J0_0"}

    for mode in ("split", "symmetric"):
        ctrl = MaxPressureController(signal_mode=mode)
        assert ctrl.obs_dim == 36
        assert len(ctrl.ORDERED_INCOMING_LANES) == 16
        assert ctrl.phase_incoming_lanes == BaseTrafficController.PHASE_TOPOLOGIES[mode]["incoming"]
        assert ctrl.phase_outgoing_lanes == BaseTrafficController.PHASE_TOPOLOGIES[mode]["outgoing"]
        for p in range(4):
            assert rtor_lanes.isdisjoint(ctrl.phase_incoming_lanes[p])
            assert len(ctrl.phase_incoming_lanes[p]) == len(ctrl.phase_outgoing_lanes[p])
        assert ctrl.min_green == 15.0
        assert ctrl.motorcycle_pcu == 0.25
        assert ctrl.car_pcu == 1.0
        assert ctrl.bus_pcu == 2.0


def test_max_pressure_logic_and_min_green_15s(dummy_obs):
    """Verify MaxPressureController enforces min_green=15s (including yellow subtraction) on 5x3."""
    ctrl = MaxPressureController(min_green=15.0, default_delta_time=5.0, signal_mode="split")
    ctrl.reset()

    high_east_queues_pcu = {lane: 0.0 for lane in SumoIntersectionEnv.INCOMING_LANES}
    high_east_queues_pcu["E2J0_1"] = 25.0
    high_east_queues_pcu["E2J0_2"] = 25.0

    # t=0: starts at phase 0
    assert ctrl.act(dummy_obs, {"step_time": 0.0, "lane_queues_pcu": high_east_queues_pcu, "outflow_lane_pcu": {}}) == 0
    # t=5s (< 15s): must hold phase 0
    assert ctrl.act(dummy_obs, {"step_time": 5.0, "lane_queues_pcu": high_east_queues_pcu, "outflow_lane_pcu": {}}) == 0
    # t=15s with 3s yellow -> only 12s effective green (< 15s): must STILL hold phase 0
    assert ctrl.act(
        dummy_obs,
        {"step_time": 15.0, "step_yellow_time_s": 3.0, "lane_queues_pcu": high_east_queues_pcu, "outflow_lane_pcu": {}},
    ) == 0
    # t=20s (17s effective green >= 15s): switches to phase 1 (EAST_ALL in split mode)
    assert ctrl.act(
        dummy_obs,
        {"step_time": 20.0, "step_yellow_time_s": 0.0, "lane_queues_pcu": high_east_queues_pcu, "outflow_lane_pcu": {}},
    ) == 1


def test_q_learning_discretization_and_update(dummy_obs, dummy_info):
    """Verify QLearningController 32D 864-state discretization (split & symmetric), dur_bin, load_bin, and Bellman update."""
    ctrl = QLearningController(learning_rate=0.2, discount_factor=0.98, epsilon=0.5, seed=42, signal_mode="split")
    ctrl.reset()

    assert ctrl.obs_dim == 36
    assert ctrl.bus_pcu == 2.0
    assert ctrl.NUM_STATES == 864

    state_idx = ctrl.discretize_state(dummy_obs, dummy_info)
    assert 0 <= state_idx < 864, f"State index {state_idx} out of range [0, 863]"

    # Low boundary: phase 0, zero queues, short green (obs[31]=0.0 -> dur_bin=0), normal load -> state 0
    obs_low = np.zeros(36, dtype=np.float32)
    obs_low[24] = 1.0  # curr_ph = 0
    obs_low[28:31] = [0.70, 0.25, 0.05]
    assert ctrl.discretize_state(obs_low) == 0

    # High boundary: phase 3 (WEST_ALL), massive NORTH_ALL demand, high WEST_ALL demand, 100% buses (pcu=2.0) -> load_bin=1
    obs_high = np.zeros(32, dtype=np.float32)
    obs_high[27] = 1.0  # curr_ph = 3 (WEST_ALL)
    obs_high[1:3] = 1.0  # massive N_S (3 lanes) + N_L demand -> max_ph = 0 (total > 144 PCU -> load_bin=1)
    obs_high[10:12] = 0.8  # massive W_S + W_L demand -> curr_bin = 2
    obs_high[30] = 1.0  # 100% buses (pcu=2.0)
    assert ctrl.discretize_state(obs_high) == 697  # ((116 * 3 + 0) * 2) + load_bin=1
    obs_high[31] = 0.25  # 30s green -> medium green (dur_bin=1)
    assert ctrl.discretize_state(obs_high) == 699
    obs_high[31] = 0.50  # 60s green -> long green (dur_bin=2)
    assert ctrl.discretize_state(obs_high) == 701

    # Verify load_bin separates normal vs peak congestion even with identical phase/curr/gap/dur
    obs_norm_load = np.zeros(32, dtype=np.float32)
    obs_norm_load[24] = 1.0
    obs_norm_load[29] = 1.0  # cars (pcu=1.0)
    info_norm_load = {
        "current_action": 0,
        "lane_queues_pcu": {"N2J0_1": 24.0, "N2J0_2": 24.0, "N2J0_3": 24.0, "N2J0_4": 24.0, "E2J0_1": 10.0},
    }  # total = 106.0 / 12 <= 12.0 -> load_bin = 0
    info_peak_load = {
        "current_action": 0,
        "lane_queues_pcu": {"N2J0_1": 30.0, "N2J0_2": 30.0, "N2J0_3": 30.0, "N2J0_4": 30.0, "E2J0_1": 60.0},
    }  # total = 180.0 / 12 > 12.0 -> load_bin = 1
    assert ctrl.discretize_state(obs_norm_load, info_norm_load) != ctrl.discretize_state(obs_norm_load, info_peak_load)

    # Symmetric mode discretization check
    ctrl_sym = QLearningController(signal_mode="symmetric", seed=42)
    assert ctrl_sym.phase_lane_counts == (6, 2, 2, 2)
    assert 0 <= ctrl_sym.discretize_state(dummy_obs, dummy_info) < 864

    next_obs = dummy_obs * 0.8
    next_obs[24:28] = dummy_obs[24:28]
    next_obs[28:31] = dummy_obs[28:31]
    res = ctrl.update(
        obs=dummy_obs,
        action=0,
        reward=-5.0,
        next_obs=next_obs,
        done=False,
        info=dummy_info,
    )
    assert res is not None
    assert "td_error" in res
    assert "new_q" in res
    assert "alpha_eff" in res
    assert "gamma_eff" in res
    assert ctrl.q_table.shape == (864, 4)
    assert ctrl.visit_counts.shape == (864, 4)
    assert ctrl.visit_counts[state_idx, 0] == 1
    assert ctrl.q_table[state_idx, 0] != 0.0


def test_q_learning_pre_post_state_separation_and_compat():
    """Verify pre-step and post-step states remain distinct across 7/6/5-arg update calls at 32D."""
    pre_obs = np.zeros(32, dtype=np.float32)
    pre_obs[24] = 1.0  # phase 0 (NORTH_ALL in split)
    pre_obs[29] = 1.0  # cars
    pre_info = {
        "current_action": 0,
        "lane_queues_pcu": {"E2J0_1": 20.0, "E2J0_2": 20.0},
    }

    post_obs = np.zeros(32, dtype=np.float32)
    post_obs[25] = 1.0  # switched to phase 1 (EAST_ALL in split)
    post_obs[29] = 1.0
    post_info = {
        "current_action": 1,
        "lane_queues_pcu": {"N2J0_1": 15.0, "N2J0_2": 15.0},
    }

    ctrl7 = QLearningController(training=True, seed=42, signal_mode="split")
    res7 = ctrl7.update(pre_obs, 1, -10.0, post_obs, False, pre_info, post_info)
    assert res7 is not None
    assert res7["state"] != res7["next_state"]

    ctrl6 = QLearningController(training=False, seed=42, signal_mode="split")
    _ = ctrl6.act(pre_obs, pre_info)
    res6 = ctrl6.update(pre_obs, 1, -10.0, post_obs, False, post_info)
    assert res6 is not None
    assert res6["state"] == res7["state"]
    assert res6["next_state"] == res7["next_state"]

    ctrl5 = QLearningController(training=True, seed=42, signal_mode="split")
    res5 = ctrl5.update(pre_obs, 1, -10.0, post_obs, False)
    assert res5 is not None


def test_q_learning_visit_counts_masking_and_fallback():
    """Verify visit-count masking prevents unvisited 0.0 entries from beating negative Q-values."""
    ctrl = QLearningController(
        learning_rate=0.2,
        min_learning_rate=0.02,
        lr_decay_rate=0.005,
        discount_factor=0.98,
        training=False,
        seed=42,
        signal_mode="split",
    )

    obs = np.zeros(32, dtype=np.float32)
    obs[24] = 1.0  # current_phase = 0
    obs[29] = 1.0  # cars
    info_high_east = {
        "current_action": 0,
        "lane_queues_pcu": {"E2J0_1": 15.0, "E2J0_2": 15.0},
    }

    # Unvisited state -> heuristic fallback chooses phase 1 (EAST_ALL in split)
    assert ctrl.act(obs, info_high_east) == 1

    s = ctrl.discretize_state(obs, info_high_east)
    ctrl.q_table[s, 0] = -15.0
    ctrl.visit_counts[s, 0] = 5
    assert ctrl.act(obs, info_high_east) == 0

    ctrl.q_table[s, 1] = -5.0
    ctrl.visit_counts[s, 1] = 3
    assert ctrl.act(obs, info_high_east) == 1

    next_obs = obs.copy()
    next_obs[24] = 0.0
    next_obs[25] = 1.0  # phase 1
    info_next = {
        "current_action": 1,
        "lane_queues_pcu": {"N2J0_1": 15.0, "N2J0_2": 10.0},
    }
    s_next = ctrl.discretize_state(next_obs, info_next)
    ctrl.q_table[s_next, 1] = -20.0
    ctrl.visit_counts[s_next, 1] = 4

    res = ctrl.update(obs, 0, -2.0, next_obs, False, info_high_east, info_next)
    assert res is not None
    expected_gamma = 0.98
    expected_target = -2.0 + expected_gamma * (-20.0)
    expected_alpha = max(0.02, 0.2 / (1.0 + 0.005 * (5 + 3)))
    expected_q = -15.0 + expected_alpha * (expected_target - (-15.0))
    assert np.isclose(res["new_q"], expected_q, atol=1e-4)
    assert res["visit_count"] == 6


def test_q_learning_semi_mdp_gamma_eff():
    """Verify Semi-MDP discount gamma_eff scales with dt=5s (stay) vs dt=18s (switch)."""
    ctrl = QLearningController(
        learning_rate=0.2,
        discount_factor=0.95,
        dt_stay=5.0,
        dt_switch=18.0,
        training=True,
        seed=42,
    )

    obs = np.zeros(32, dtype=np.float32)
    obs[24] = 1.0
    next_obs = np.zeros(32, dtype=np.float32)
    next_obs[25] = 1.0
    pre_info = {"current_action": 0, "lane_queues_pcu": {"N2J0_1": 2.0}}
    post_info = {"current_action": 1, "lane_queues_pcu": {"E2J0_1": 2.0}}

    res_stay = ctrl.update(obs, 0, -4.0, obs, False, pre_info, pre_info)
    assert res_stay is not None
    assert np.isclose(res_stay["gamma_eff"], 0.95, atol=1e-5)

    res_switch = ctrl.update(obs, 1, -4.0, next_obs, False, pre_info, post_info)
    assert res_switch is not None
    assert np.isclose(res_switch["gamma_eff"], 0.95 ** (18.0 / 5.0), atol=1e-5)


def test_replay_buffer_vectorized_ring_and_sample():
    """Verify vectorized NumPy ReplayBuffer preallocation, wrap-around, and tensor sampling at 36D."""
    buf = ReplayBuffer(capacity=4, obs_dim=36, seed=42)
    assert buf.obs.shape == (4, 36)
    assert buf.next_obs.shape == (4, 36)
    assert len(buf) == 0

    for i in range(6):
        o = np.full((36,), float(i), dtype=np.float32)
        no = np.full((36,), float(i + 1), dtype=np.float32)
        buf.push(o, i % 4, -float(i), no, done=(i == 5), gamma_eff=0.95)

    assert len(buf) == 4
    assert buf._ptr == 2  # wrapped around twice

    obs_t, act_t, rew_t, next_obs_t, done_t, gamma_t = buf.sample(3, torch.device("cpu"))
    assert obs_t.shape == (3, 36) and obs_t.dtype == torch.float32
    assert act_t.shape == (3,) and act_t.dtype == torch.int64
    assert rew_t.shape == (3,) and rew_t.dtype == torch.float32
    assert next_obs_t.shape == (3, 36) and next_obs_t.dtype == torch.float32
    assert done_t.shape == (3,) and done_t.dtype == torch.float32
    assert gamma_t.shape == (3,) and gamma_t.dtype == torch.float32


def test_dqn_learning_step(dummy_obs):
    """Verify DQNController 36D replay buffer sampling, loss calculation, and weight updates."""
    ctrl = DQNController(
        obs_dim=36,
        action_dim=4,
        lr=1e-3,
        batch_size=4,
        buffer_capacity=100,
        target_update_freq=5,
        training=True,
        seed=42,
    )
    ctrl.reset()

    update_res = None
    for i in range(10):
        next_obs = np.clip(dummy_obs + 0.01 * i, 0.0, 1.0)
        res = ctrl.update(
            obs=dummy_obs,
            action=i % 4,
            reward=-1.0,
            next_obs=next_obs,
            done=False,
        )
        if res is not None:
            update_res = res

    assert update_res is not None
    assert "loss" in update_res
    assert isinstance(update_res["loss"], float)
    assert update_res["loss"] >= 0.0
    assert update_res["step"] >= 1


def test_early_stopping_monitor_two_branches():
    """Verify EarlyStoppingMonitor triggers EARLY_STOP_BAD and EARLY_STOP_CONVERGED accurately."""
    # Branch 1a: Immediate EARLY_STOP_BAD on NaN or safety violation
    mon_nan = EarlyStoppingMonitor(baseline_wait=50.0, baseline_thru=7000.0)
    dec, _ = mon_nan.step(1, 0.9, {"mean_wait": 40.0, "mean_thru": 7100.0, "zero_starvation": True}, has_nan=True)
    assert dec == "EARLY_STOP_BAD"

    mon_col = EarlyStoppingMonitor(baseline_wait=50.0, baseline_thru=7000.0)
    dec, _ = mon_col.step(
        1, 0.9, {"mean_wait": 40.0, "mean_thru": 7100.0, "zero_starvation": True, "collisions": 1}
    )
    assert dec == "EARLY_STOP_BAD"

    # Branch 1b: Post-warmup failure to beat FixedTime; bad_streak does NOT increment while improving >= min_delta
    mon_bad = EarlyStoppingMonitor(
        baseline_wait=50.0,
        baseline_thru=7000.0,
        warmup_cycles=2,
        patience_bad=3,
        min_delta=1.5,
        min_epsilon_for_stop=0.15,
    )
    assert mon_bad.step(1, 0.5, {"mean_wait": 60.0, "mean_thru": 6500.0, "zero_starvation": True})[0] == "CONTINUE"
    assert mon_bad.step(2, 0.10, {"mean_wait": 60.0, "mean_thru": 6500.0, "zero_starvation": True})[0] == "CONTINUE"
    # Improving >= min_delta below baseline keeps bad_streak == 0
    dec_imp1, reason_imp1 = mon_bad.step(3, 0.10, {"mean_wait": 55.0, "mean_thru": 7000.0, "zero_starvation": True})
    assert dec_imp1 == "CONTINUE" and reason_imp1 == "improving_below_baseline" and mon_bad.bad_streak == 0
    dec_imp2, reason_imp2 = mon_bad.step(4, 0.10, {"mean_wait": 52.0, "mean_thru": 7000.0, "zero_starvation": True})
    assert dec_imp2 == "CONTINUE" and reason_imp2 == "improving_below_baseline" and mon_bad.bad_streak == 0
    # Non-improving cycles (< min_delta) increment bad_streak until patience_bad=3 -> EARLY_STOP_BAD
    assert mon_bad.step(5, 0.10, {"mean_wait": 52.0, "mean_thru": 7000.0, "zero_starvation": True})[0] == "CONTINUE"
    assert mon_bad.step(6, 0.10, {"mean_wait": 51.5, "mean_thru": 7000.0, "zero_starvation": True})[0] == "CONTINUE"
    dec_bad, _ = mon_bad.step(7, 0.10, {"mean_wait": 51.5, "mean_thru": 7000.0, "zero_starvation": True})
    assert dec_bad == "EARLY_STOP_BAD"

    # Branch 2: Post-warmup beating FixedTime + plateau < min_delta for patience_good cycles -> EARLY_STOP_CONVERGED
    mon_conv = EarlyStoppingMonitor(
        baseline_wait=50.0,
        baseline_thru=7000.0,
        warmup_cycles=2,
        patience_good=3,
        min_delta=1.5,
        min_epsilon_for_stop=0.15,
    )
    assert mon_conv.step(1, 0.50, {"mean_wait": 45.0, "mean_thru": 7100.0, "zero_starvation": True})[0] == "CONTINUE"
    assert mon_conv.step(2, 0.20, {"mean_wait": 42.0, "mean_thru": 7100.0, "zero_starvation": True})[0] == "CONTINUE"
    assert mon_conv.step(3, 0.10, {"mean_wait": 41.5, "mean_thru": 7100.0, "zero_starvation": True})[0] == "CONTINUE"
    assert mon_conv.step(4, 0.10, {"mean_wait": 41.2, "mean_thru": 7100.0, "zero_starvation": True})[0] == "CONTINUE"
    dec_conv, _ = mon_conv.step(5, 0.10, {"mean_wait": 41.0, "mean_thru": 7100.0, "zero_starvation": True})
    assert dec_conv == "EARLY_STOP_CONVERGED"

    # Per-regime tracking: beats overall mean, but fails on peak regime -> EARLY_STOP_BAD
    mon_regime = EarlyStoppingMonitor(
        baseline_wait=280.0,
        baseline_thru=6000.0,
        warmup_cycles=1,
        patience_bad=2,
        min_epsilon_for_stop=0.15,
        regime_baselines={
            "normal": {"mean_wait": 60.0, "mean_thru": 7000.0},
            "peak": {"mean_wait": 500.0, "mean_thru": 5000.0},
        },
    )
    regime_fail_metrics = {
        "mean_wait": 270.0,
        "mean_thru": 6100.0,
        "zero_starvation": True,
        "by_regime": {
            "normal": {"mean_wait": 30.0, "mean_thru": 7100.0, "zero_starvation": True},
            "peak": {"mean_wait": 510.0, "mean_thru": 5100.0, "zero_starvation": True},
        },
    }
    assert mon_regime.step(1, 0.50, regime_fail_metrics)[0] == "CONTINUE"
    assert mon_regime.step(2, 0.10, regime_fail_metrics)[0] == "CONTINUE"
    dec_reg, _ = mon_regime.step(3, 0.10, regime_fail_metrics)
    assert dec_reg == "EARLY_STOP_BAD"

    # Normal-regime 5% tolerance band: improving >= min_delta -> CONTINUE, plateau -> EARLY_STOP_BAD (no hang)
    mon_tol = EarlyStoppingMonitor(
        baseline_wait=280.0,
        baseline_thru=6000.0,
        warmup_cycles=1,
        patience_bad=2,
        min_delta=1.5,
        min_epsilon_for_stop=0.15,
        regime_baselines={
            "normal": {"mean_wait": 60.0, "mean_thru": 7000.0},
            "peak": {"mean_wait": 500.0, "mean_thru": 5000.0},
        },
    )
    def _tol_metrics(normal_wait: float, peak_wait: float) -> dict:
        return {
            "mean_wait": 0.5 * (normal_wait + peak_wait),
            "mean_thru": 6100.0,
            "zero_starvation": True,
            "by_regime": {
                "normal": {"mean_wait": normal_wait, "mean_thru": 7100.0, "zero_starvation": True},
                "peak": {"mean_wait": peak_wait, "mean_thru": 5100.0, "zero_starvation": True},
            },
        }

    # Warmup seeds best_any_wait=271.5 (normal=63.0 +5% > 60.0, peak=480.0 < 500.0)
    assert mon_tol.step(1, 0.50, _tol_metrics(63.0, 480.0))[0] == "CONTINUE"
    # Improving >= min_delta inside tolerance band -> CONTINUE, bad_streak == 0
    dec_tol_imp, reason_tol_imp = mon_tol.step(2, 0.10, _tol_metrics(62.0, 474.0))
    assert dec_tol_imp == "CONTINUE" and reason_tol_imp == "improving_within_normal_tolerance"
    assert mon_tol.bad_streak == 0
    # Plateaued inside tolerance band for patience_bad=2 -> EARLY_STOP_BAD
    dec_tol_1, reason_tol_1 = mon_tol.step(3, 0.10, _tol_metrics(61.5, 474.0))
    assert dec_tol_1 == "CONTINUE" and reason_tol_1 == "within_normal_tolerance_streak_1"
    dec_tol_2, reason_tol_2 = mon_tol.step(4, 0.10, _tol_metrics(61.5, 474.0))
    assert dec_tol_2 == "EARLY_STOP_BAD" and "normal-regime tolerance band" in reason_tol_2

    # Safe plateau with valid best checkpoint is non-fatal; NaN/safety/missing best is fatal
    safe_val = {"zero_starvation": True, "collisions": 0, "teleports": 0, "has_nan": False}
    assert not _is_fatal_early_stop(last_val=safe_val, best_val=safe_val, has_nan=False)
    assert _is_fatal_early_stop(last_val=safe_val, best_val=safe_val, has_nan=True)
    assert _is_fatal_early_stop(last_val={**safe_val, "collisions": 1}, best_val=safe_val, has_nan=False)
    assert _is_fatal_early_stop(last_val=safe_val, best_val=None, has_nan=False)
    assert _is_fatal_early_stop(last_val=safe_val, best_val={**safe_val, "zero_starvation": False}, has_nan=False)


def test_compute_eff_reward_non_positive_and_semi_mdp_scaling():
    """Verify _compute_eff_reward rewards queue reduction, penalizes switches, and ignores backlog."""
    zero_info = {"total_queue_pcu": 0.0, "total_queue": 0, "step_yellow_time_s": 0.0}
    assert _compute_eff_reward(zero_info, zero_info, action=0, prev_phase=0) == 0.0

    # Clearing queue yields positive reward, independent of pending_backlog/total_waiting_time
    info_drop_prev = {"total_queue_pcu": 30.0, "total_queue": 40, "total_waiting_time": 100.0, "pending_backlog": 500}
    info_drop_next = {
        "total_queue_pcu": 0.0,
        "total_queue": 0,
        "total_waiting_time": 1000.0,
        "pending_backlog": 0,
        "step_yellow_time_s": 0.0,
        "step_dt_s": 5.0,
    }
    r_drop = _compute_eff_reward(info_drop_prev, info_drop_next, action=0, prev_phase=0)
    assert r_drop > 0.0

    # Independent of pending_backlog and cumulative total_waiting_time
    info_no_extra_prev = {"total_queue_pcu": 20.0, "total_queue": 20}
    info_no_extra_next = {"total_queue_pcu": 25.0, "total_queue": 25, "step_yellow_time_s": 0.0, "step_dt_s": 5.0}
    info_extra_prev = {**info_no_extra_prev, "total_waiting_time": 9999.0, "pending_backlog": 9999}
    info_extra_next = {**info_no_extra_next, "total_waiting_time": 12345.0, "pending_backlog": 10}
    r_stay = _compute_eff_reward(info_no_extra_prev, info_no_extra_next, action=0, prev_phase=0)
    r_stay_extra = _compute_eff_reward(info_extra_prev, info_extra_next, action=0, prev_phase=0)
    assert np.isclose(r_stay, r_stay_extra, atol=1e-9)
    assert r_stay < 0.0  # Queue grew -> negative

    # Switch (dt=18s + yellow) pays clearance penalty on equal queue delta
    info_switch_next = {"total_queue_pcu": 25.0, "total_queue": 25, "step_yellow_time_s": 3.0, "step_dt_s": 18.0}
    r_switch = _compute_eff_reward(info_no_extra_prev, info_switch_next, action=1, prev_phase=0)
    assert r_switch < r_stay < 0.0


def test_compute_q_learning_reward_pending_and_holding():
    """Verify Q-Learning Semi-MDP reward penalizes pending_vehicles_end growth and dt holding cost."""
    prev_info = {"total_queue_pcu": 40.0, "total_queue": 40, "pending_vehicles_end": 10}
    next_stay_clear = {
        "total_queue_pcu": 40.0,
        "total_queue": 40,
        "pending_vehicles_end": 10,
        "step_yellow_time_s": 0.0,
        "step_dt_s": 5.0,
    }
    next_stay_backlog = {
        **next_stay_clear,
        "pending_vehicles_end": 30,
    }
    r_clean = _compute_q_learning_reward(prev_info, next_stay_clear, action=0, prev_phase=0, dt=5.0)
    r_backlog = _compute_q_learning_reward(prev_info, next_stay_backlog, action=0, prev_phase=0, dt=5.0)
    assert r_backlog < r_clean < 0.0

    # Equal queue snapshot: 18s switch pays holding over 18s + yellow + switch penalty vs 5s stay
    next_switch_same = {
        **next_stay_clear,
        "step_yellow_time_s": 3.0,
        "step_dt_s": 18.0,
    }
    r_switch = _compute_q_learning_reward(prev_info, next_switch_same, action=1, prev_phase=0, dt=18.0)
    assert r_switch < r_clean < 0.0


def test_q_learning_restricts_actions_to_stay_or_target_phase():
    """Verify QLearningController never switches to empty/non-max phases during training or eval."""
    obs = np.zeros(32, dtype=np.float32)
    obs[24] = 1.0  # current phase = 0
    obs[29] = 1.0
    info = {
        "current_action": 0,
        "lane_queues_pcu": {"N2J0_1": 2.0, "E2J0_1": 20.0, "E2J0_2": 20.0, "S2J0_1": 0.0, "W2J0_1": 0.0},
    }  # max_ph = 1

    ctrl_train = QLearningController(epsilon=1.0, training=True, seed=42, signal_mode="split")
    sampled = {ctrl_train.act(obs, info) for _ in range(40)}
    assert sampled.issubset({0, 1}), f"Training sampled invalid non-max actions: {sampled}"

    ctrl_eval = QLearningController(training=False, seed=42, signal_mode="split")
    s = ctrl_eval.discretize_state(obs, info)
    ctrl_eval.q_table[s, 2] = 999.0  # Poisoned non-target action
    ctrl_eval.visit_counts[s, 2] = 50
    ctrl_eval.q_table[s, 0] = -1.0
    ctrl_eval.visit_counts[s, 0] = 5
    ctrl_eval.q_table[s, 1] = -0.5
    ctrl_eval.visit_counts[s, 1] = 5
    assert ctrl_eval.act(obs, info) == 1


def test_compute_eff_reward_excludes_rtor_lanes():
    """Verify _compute_eff_reward ignores halting queues on RTOR (_0) lanes when lane dicts exist."""
    rtor_only_info = {
        "total_queue_pcu": 15.0,
        "total_queue": 12,
        "lane_queues_pcu": {"N2J0_0": 5.0, "S2J0_0": 5.0, "E2J0_0": 3.0, "W2J0_0": 2.0, "N2J0_1": 0.0},
        "lane_queues": {"N2J0_0": 4, "S2J0_0": 4, "E2J0_0": 2, "W2J0_0": 2, "N2J0_1": 0},
        "step_yellow_time_s": 0.0,
        "step_dt_s": 5.0,
    }
    assert _compute_eff_reward(rtor_only_info, rtor_only_info, action=0, prev_phase=0) == 0.0

    mixed_info = {
        "total_queue_pcu": 17.0,
        "total_queue": 14,
        "lane_queues_pcu": {"N2J0_0": 15.0, "N2J0_1": 2.0},
        "lane_queues": {"N2J0_0": 12, "N2J0_1": 2},
        "step_yellow_time_s": 0.0,
        "step_dt_s": 5.0,
    }
    ctrl_only_info = {
        "total_queue_pcu": 2.0,
        "total_queue": 2,
        "lane_queues_pcu": {"N2J0_0": 0.0, "N2J0_1": 2.0},
        "lane_queues": {"N2J0_0": 0, "N2J0_1": 2},
        "step_yellow_time_s": 0.0,
        "step_dt_s": 5.0,
    }
    assert np.isclose(
        _compute_eff_reward(mixed_info, mixed_info, action=0, prev_phase=0),
        _compute_eff_reward(ctrl_only_info, ctrl_only_info, action=0, prev_phase=0),
        atol=1e-9,
    )


# -----------------------------------------------------------------------------
# 2. Checkpoint Save and Load Tests (40D, Split & Symmetric)
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("signal_mode", ["split", "symmetric"])
def test_save_and_load_controllers(tmp_path, dummy_obs, signal_mode):
    """Verify save and load serialization for all controllers at obs_dim=32 and both signal modes."""
    ft_ctrl = FixedTimeController(signal_mode=signal_mode, phase_durations={0: 35.0, 1: 15.0, 2: 20.0, 3: 20.0})
    ft_file = str(tmp_path / f"fixed_time_{signal_mode}.json")
    ft_ctrl.save(ft_file)
    ft_loaded = FixedTimeController()
    ft_loaded.load(ft_file)
    assert ft_loaded.obs_dim == 36
    assert ft_loaded.signal_mode == signal_mode
    assert ft_loaded.phase_durations[0] == 35.0
    assert ft_loaded.phase_durations[2] == 20.0

    mp_ctrl = MaxPressureController(signal_mode=signal_mode, min_green=15.0, motorcycle_pcu=0.3, bus_pcu=2.5)
    mp_file = str(tmp_path / f"max_pressure_{signal_mode}.json")
    mp_ctrl.save(mp_file)
    mp_loaded = MaxPressureController()
    mp_loaded.load(mp_file)
    assert mp_loaded.obs_dim == 36
    assert mp_loaded.signal_mode == signal_mode
    assert mp_loaded.min_green == 15.0
    assert mp_loaded.motorcycle_pcu == 0.3
    assert mp_loaded.bus_pcu == 2.5

    ql_ctrl = QLearningController(signal_mode=signal_mode, learning_rate=0.2, epsilon=0.42, seed=42)
    ql_ctrl.q_table[10, 2] = 42.5
    ql_ctrl.visit_counts[10, 2] = 7
    ql_file = str(tmp_path / f"q_table_{signal_mode}.npz")
    ql_ctrl.save(ql_file)
    ql_loaded = QLearningController()
    ql_loaded.load(ql_file)
    assert ql_loaded.obs_dim == 36
    assert ql_loaded.signal_mode == signal_mode
    assert np.isclose(ql_loaded.q_table[10, 2], 42.5)
    assert ql_loaded.visit_counts[10, 2] == 7

    dqn_ctrl = DQNController(obs_dim=36, signal_mode=signal_mode, lr=2e-3, epsilon=0.33, seed=42)
    dqn_file = str(tmp_path / f"dqn_checkpoint_{signal_mode}.pt")
    dqn_ctrl.save(dqn_file)
    dqn_loaded = DQNController(obs_dim=36, lr=1e-3)
    dqn_loaded.load(dqn_file)
    assert np.isclose(dqn_loaded.epsilon, 0.33)
    assert dqn_loaded.lr == 2e-3
    assert dqn_loaded.obs_dim == 36
    assert dqn_loaded.signal_mode == signal_mode

    with torch.no_grad():
        t_obs = torch.as_tensor(dummy_obs, dtype=torch.float32).unsqueeze(0)
        q_orig = dqn_ctrl.policy_net(t_obs)
        q_loaded = dqn_loaded.policy_net(t_obs)
        assert torch.allclose(q_orig, q_loaded, atol=1e-6)


# -----------------------------------------------------------------------------
# 3. 100-Step Simulation Integration Tests on SumoIntersectionEnv (All 4 Algos x 2 Modes)
# -----------------------------------------------------------------------------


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
    """Execute 100 steps for each controller (split & symmetric) in 5x3 SumoIntersectionEnv."""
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
        lateral_resolution=0.75,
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
            assert action in [0, 1, 2, 3], f"Invalid action {action} from {controller_class.__name__}"

            next_obs, reward, terminated, truncated, info = env.step(action)
            assert isinstance(next_obs, np.ndarray)
            assert next_obs.shape == (36,)
            assert np.all(next_obs >= 0.0) and np.all(next_obs <= 1.0)
            assert isinstance(reward, float)

            controller.update(obs, action, reward, next_obs, terminated or truncated, info)

            obs = next_obs
            step_count += 1
            if terminated or truncated:
                break

        assert step_count == 100, f"Expected 100 steps, completed {step_count}"
        assert info["collisions"] == 0, f"Collisions detected: {info['collisions']}"
        assert info["teleports"] == 0, f"Teleports detected: {info['teleports']}"
        assert info["throughput"] >= 0
    finally:
        env.close()


# -----------------------------------------------------------------------------
# 4. Bugfix Regression Tests (40D / 5x3)
# -----------------------------------------------------------------------------


def test_max_pressure_rtor_excluded_and_hysteresis():
    """Regression: all 4 RTOR _0 lanes excluded and hysteresis prevents rapid switching."""
    rtor_lanes = {"N2J0_0", "S2J0_0", "E2J0_0", "W2J0_0"}
    ctrl = MaxPressureController(min_green=15.0, hysteresis=1.0, signal_mode="split")
    for p in range(4):
        assert rtor_lanes.isdisjoint(ctrl.phase_incoming_lanes[p])

    ctrl.reset()
    obs = np.zeros(32, dtype=np.float32)
    lane_q = {lane: 0.0 for lane in SumoIntersectionEnv.INCOMING_LANES}
    out_q = {lane: 0.0 for lane in SumoIntersectionEnv.OUTGOING_LANES}
    lane_q["E2J0_1"] = 0.5  # phase 1 total pressure = 0.5 (< hysteresis 1.0)
    info = {"step_time": 0.0, "lane_queues_pcu": lane_q, "outflow_lane_pcu": out_q}
    assert ctrl.act(obs, info) == 0
    info["step_time"] = 20.0
    assert ctrl.act(obs, info) == 0


def test_q_learning_starvation_guard_forces_unserved_phase():
    """Regression: QLearningController forces starved phase when time_since_served >= max_red_time."""
    ctrl = QLearningController(training=False, max_red_time=120.0, seed=42, signal_mode="split")
    ctrl.reset()
    obs = np.zeros(32, dtype=np.float32)
    obs[10] = 0.5  # Non-zero demand on W_S (phase 3 in split)
    obs[24:28] = [1.0, 0.0, 0.0, 0.0]

    ctrl.q_table[:, 0] = 100.0
    ctrl.visit_counts[:, 0] = 10
    ctrl.last_step_time = 120.0
    ctrl.time_since_served = [0.0, 30.0, 30.0, 125.0]

    action = ctrl.act(obs, {"step_time": 125.0, "current_action": 0})
    assert action == 3


def test_dqn_semi_mdp_gamma_eff_and_finite_update(dummy_obs):
    """Regression: DQNController stores Semi-MDP gamma_eff and produces finite loss at 36D."""
    ctrl = DQNController(obs_dim=36, gamma=0.95, batch_size=4, replay_start_size=4, seed=42)
    next_obs = np.clip(dummy_obs + 0.05, 0.0, 1.0).astype(np.float32)

    ctrl.update(dummy_obs, 0, -10.0, next_obs, False, {"step_time": 5.0})
    assert np.isclose(ctrl.buffer.gammas[0], 0.95)

    ctrl.update(dummy_obs, 1, -10.0, next_obs, False, {"step_time": 23.0})
    assert np.isclose(ctrl.buffer.gammas[1], 0.95 ** (18.0 / 5.0))

    ctrl.update(dummy_obs, 0, -10.0, next_obs, False, {"step_time": 28.0})
    res = ctrl.update(dummy_obs, 2, -10.0, next_obs, False, {"step_time": 46.0})
    assert res is not None and np.isfinite(res["loss"])


def test_max_pressure_total_pcu_and_approaching_vehicles():
    """MaxPressure 1A weights 6-lane symmetric NS_STRAIGHT, protects green platoon, and ignores red moving vehicles."""
    ctrl = MaxPressureController(min_green=15.0, hysteresis=1.0, signal_mode="symmetric")
    ctrl.reset()

    in_pcu = {lane: 0.0 for lane in SumoIntersectionEnv.INCOMING_LANES}
    for lane in ["N2J0_1", "N2J0_2", "N2J0_3", "S2J0_1", "S2J0_2", "S2J0_3"]:
        in_pcu[lane] = 2.0  # 12.0 total PCU
    for lane in ["E2J0_1", "W2J0_1"]:
        in_pcu[lane] = 3.0  # 6.0 total PCU
    out_pcu = {lane: 0.0 for lane in SumoIntersectionEnv.OUTGOING_LANES}

    p0 = ctrl.compute_phase_pressure(0, in_pcu, out_pcu, 1.0)
    p2 = ctrl.compute_phase_pressure(2, in_pcu, out_pcu, 1.0)
    assert p0 > p2, f"6-lane NS_STRAIGHT total PCU pressure ({p0}) must exceed 2-lane EW_STRAIGHT ({p2})"

    # Advanced-MP: RED phases ignore moving-only vehicles in lane_effective_pcu when lane_queues_pcu is 0
    ctrl.reset()
    obs = np.zeros(32, dtype=np.float32)
    obs[24] = 1.0
    zero_q = {lane: 0.0 for lane in SumoIntersectionEnv.INCOMING_LANES}
    eff_pcu = {lane: 0.0 for lane in SumoIntersectionEnv.INCOMING_LANES}
    eff_pcu["E2J0_1"] = 10.0
    eff_pcu["W2J0_1"] = 10.0
    info_moving = {
        "step_time": 0.0,
        "lane_queues_pcu": zero_q,
        "lane_effective_pcu": eff_pcu,
        "outflow_lane_pcu": out_pcu,
    }
    assert ctrl.act(obs, info_moving) == 0
    info_moving["step_time"] = 20.0
    assert ctrl.act(obs, info_moving) == 0, "RED phase moving vehicles alone must not trigger switch under Advanced-MP"

    # Green platoon protection: GREEN phase uses lane_effective_pcu, RED phase uses lane_queues_pcu
    ctrl.reset()
    green_eff = {lane: 0.0 for lane in SumoIntersectionEnv.INCOMING_LANES}
    green_eff["N2J0_1"] = 10.0
    red_q = {lane: 0.0 for lane in SumoIntersectionEnv.INCOMING_LANES}
    red_q["E2J0_1"] = 3.0
    red_q["W2J0_1"] = 3.0  # 6.0 <= 10.0 + 1.0
    info_platoon = {
        "step_time": 0.0,
        "lane_queues_pcu": red_q,
        "lane_effective_pcu": green_eff,
        "outflow_lane_pcu": {"J02E_1": 100.0, "J02W_1": 100.0},  # border_sink_exit=True ignores outflow
    }
    assert ctrl.act(obs, info_platoon) == 0
    info_platoon["step_time"] = 20.0
    assert ctrl.act(obs, info_platoon) == 0, "Green platoon eff_pcu=10 must hold against red_q=6"
    red_q["E2J0_1"] = 8.0
    red_q["W2J0_1"] = 8.0  # 16.0 > 10.0 + 1.0
    info_platoon["step_time"] = 25.0
    assert ctrl.act(obs, info_platoon) == 2, "Halting red queue exceeding green eff_pcu + hysteresis must switch"


def test_dqn_anti_starvation_and_no_switch_collapse(dummy_obs):
    """DQNController enforces max_red_time and scales large negative rewards without clipping."""
    ctrl = DQNController(obs_dim=36, max_red_time=120.0, training=False, seed=42, signal_mode="split")
    ctrl.reset()

    obs_starve = np.zeros(36, dtype=np.float32)
    obs_starve[24] = 1.0  # current phase 0
    obs_starve[10] = 0.5  # demand on W_S (phase 3 in split)
    obs_starve[32:36] = [0.0, 0.0, 0.9, 0.1]  # non-zero pending must NOT confuse _infer_prev_phase

    for t in [0.0, 30.0, 60.0, 90.0]:
        ctrl.act(obs_starve, {"step_time": t, "current_action": 0})
    action = ctrl.act(obs_starve, {"step_time": 125.0, "current_action": 0})
    assert action == 3, f"DQNController must force starved phase 3 after max_red_time=120s, got {action}"

    ctrl_train = DQNController(obs_dim=36, batch_size=4, replay_start_size=4, reward_scale=0.01, seed=42)
    next_obs = np.clip(dummy_obs + 0.01, 0.0, 1.0).astype(np.float32)
    ctrl_train.update(dummy_obs, 0, -2500.0, next_obs, False, {"step_dt_s": 5})
    stored_reward = float(ctrl_train.buffer.rewards[0])
    assert stored_reward < -10.0, f"Reward -2500*0.01=-25.0 should not be clipped to -10.0 (got {stored_reward})"


def test_q_learning_excludes_rtor_and_resolves_6lane_vs_2lane_demand():
    """QLearningController excludes all 4 RTOR _0 lanes and distinguishes medium vs overloaded demand."""
    for mode in ("split", "symmetric"):
        ctrl = QLearningController(training=False, seed=42, signal_mode=mode)
        ctrl.reset()
        obs_rtor = np.zeros(32, dtype=np.float32)
        obs_rtor[24] = 1.0
        for idx in (0, 3, 6, 9):  # N_R, S_R, E_R, W_R
            obs_rtor[idx] = 0.5
        info_rtor = {
            "current_action": 0,
            "lane_queues_pcu": {"N2J0_0": 20.0, "S2J0_0": 20.0, "E2J0_0": 20.0, "W2J0_0": 20.0},
        }
        assert all(d == 0.0 for d in ctrl._get_phase_demands(obs_rtor, info_rtor))
        assert all(d == 0.0 for d in ctrl._get_phase_demands(obs_rtor, None))

    ctrl_sym = QLearningController(training=False, seed=42, signal_mode="symmetric")
    obs_p0 = np.zeros(32, dtype=np.float32)
    obs_p0[24] = 1.0
    info_med = {
        "current_action": 0,
        "lane_queues_pcu": {lane: 2.5 for lane in ["N2J0_1", "N2J0_2", "N2J0_3", "S2J0_1", "S2J0_2", "S2J0_3"]},
    }
    info_over = {
        "current_action": 0,
        "lane_queues_pcu": {lane: 10.0 for lane in ["N2J0_1", "N2J0_2", "N2J0_3", "S2J0_1", "S2J0_2", "S2J0_3"]},
    }
    assert ctrl_sym.discretize_state(obs_p0, info_med) != ctrl_sym.discretize_state(obs_p0, info_over)

    obs_p2 = np.zeros(32, dtype=np.float32)
    obs_p2[26] = 1.0
    s2_med = ctrl_sym.discretize_state(obs_p2, {"current_action": 2, "lane_queues_pcu": {"E2J0_1": 3.0, "W2J0_1": 3.0}})
    s2_over = ctrl_sym.discretize_state(obs_p2, {"current_action": 2, "lane_queues_pcu": {"E2J0_1": 12.0, "W2J0_1": 12.0}})
    assert s2_med != s2_over


def test_bellman_multi_sweep_propagates_and_preserves_visits():
    """Verify multi-sweep Bellman replay propagates 2-hop value and respects update_visits=False."""
    ctrl = QLearningController(learning_rate=0.5, min_learning_rate=0.1, lr_decay_rate=0.0, discount_factor=0.90)
    transitions = [
        (0, 1, -1.0, 2, False, 0.90),
        (2, 0, -2.0, 3, False, 0.90),
        (3, 0, -4.0, 3, False, 0.90),
    ]
    _bellman_update_q_table(ctrl, transitions, update_visits=True)
    assert ctrl.visit_counts[0, 1] == 1
    assert ctrl.visit_counts[2, 0] == 1
    assert ctrl.visit_counts[3, 0] == 1
    q0_after_one = float(ctrl.q_table[0, 1])

    for _ in range(180):
        _bellman_update_q_table(ctrl, transitions, update_visits=False, alpha_cap=0.5)

    assert ctrl.visit_counts[0, 1] == 1  # Unchanged during replay sweeps
    # Fixed point: Q(3,0) = -40, Q(2,0) = -2 + 0.9*(-40) = -38, Q(0,1) = -1 + 0.9*(-38) = -35.2
    assert float(ctrl.q_table[0, 1]) < q0_after_one
    assert np.isclose(float(ctrl.q_table[0, 1]), -35.2, atol=1.5)


def test_measure_fixed_time_baseline_slices_superset_cache(tmp_path):
    """Verify single-scenario baseline slices from cached normal+peak baseline without rewriting it."""
    import json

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
    assert list(res["by_regime"].keys()) == ["normal"]
    assert len(json.loads(cache_file.read_text(encoding="utf-8"))["runs"]) == 4


def test_dqn_act_avoids_redundant_mode_toggle_in_training(monkeypatch, dummy_obs, dummy_info):
    """Verify DQNController.act() uses inference_mode without per-step eval()/train() mode toggling."""
    ctrl = DQNController(obs_dim=36, training=True, epsilon=0.0, seed=42, signal_mode="split")
    ctrl.reset()

    eval_calls = 0
    train_calls = 0
    orig_eval = ctrl.policy_net.eval
    orig_train = ctrl.policy_net.train

    def _counted_eval():
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval()

    def _counted_train(mode: bool = True):
        nonlocal train_calls
        train_calls += 1
        return orig_train(mode)

    monkeypatch.setattr(ctrl.policy_net, "eval", _counted_eval)
    monkeypatch.setattr(ctrl.policy_net, "train", _counted_train)

    a1 = ctrl.act(dummy_obs, dummy_info)
    a2 = ctrl.act(dummy_obs, dummy_info)
    assert a1 == a2 and a1 in (0, 1, 2, 3)
    assert eval_calls == 0 and train_calls == 0


def test_rollout_dqn_batch_worker_semi_mdp_and_balanced_schedule(monkeypatch):
    """Verify batched DQN rollout reuses fast env, passes scenario routes, and logs Semi-MDP rewards & gamma_eff."""
    import experiments.train_agents as ta

    ep_count, schedule = _build_balanced_cycle_schedule(["normal", "peak"], workers=4)
    assert ep_count == 6
    assert schedule == ["normal", "peak"] * 3

    sample_tasks = [{"scenario": s, "seed": i} for i, s in enumerate(schedule)]
    batches = _pack_worker_batches(sample_tasks, workers=4)
    assert len(batches) == 4  # 3 single-peak workers + 1 batched 3-normal worker
    assert sorted(len(b) for b in batches) == [1, 1, 1, 3]

    env_inits: list[dict] = []
    reset_calls: list[tuple[int, dict | None]] = []
    close_calls = 0

    obs0 = np.zeros(36, dtype=np.float32)
    obs0[24] = 1.0  # current_action = 0
    obs1 = np.zeros(36, dtype=np.float32)
    obs1[24] = 1.0
    obs2 = np.zeros(36, dtype=np.float32)
    obs2[25] = 1.0  # switched to 1

    info0 = {"current_action": 0, "lane_queues_pcu": {"N2J0_1": 20.0}, "lane_queues": {"N2J0_1": 20}, "pending_vehicles_end": 5}
    info1 = {
        "current_action": 0,
        "lane_queues_pcu": {"N2J0_1": 20.0},
        "lane_queues": {"N2J0_1": 20},
        "pending_vehicles_end": 15,
        "step_yellow_time_s": 0.0,
        "step_dt_s": 5.0,
        "total_waiting_time": 10.0,
    }
    info2 = {
        "current_action": 1,
        "lane_queues_pcu": {"N2J0_1": 20.0},
        "lane_queues": {"N2J0_1": 20},
        "pending_vehicles_end": 25,
        "step_yellow_time_s": 3.0,
        "step_dt_s": 18.0,
        "system_avg_wait_s": 42.0,
        "throughput": 100,
        "phase_switch_count": 1,
        "collisions": 0,
        "teleports": 0,
        "total_waiting_time": 20.0,
    }

    class _FakeEnv:
        RTOR_LANE_SET = SumoIntersectionEnv.RTOR_LANE_SET

        def __init__(self, **kwargs):
            env_inits.append(kwargs)
            self.sim_max_time = int(kwargs.get("sim_max_time", 3600))
            self._step = 0

        def reset(self, seed=None, options=None):
            reset_calls.append((seed, options))
            self._step = 0
            return obs0.copy(), dict(info0)

        def step(self, action):
            self._step += 1
            if self._step == 1:
                return obs1.copy(), -1.0, False, False, dict(info1)
            return obs2.copy(), -2.0, True, False, dict(info2)

        def close(self):
            nonlocal close_calls
            close_calls += 1

    monkeypatch.setattr(ta, "SumoIntersectionEnv", _FakeEnv)

    ctrl = DQNController(obs_dim=36, action_dim=4, gamma=0.92, reward_scale=0.05, device="cpu", seed=7)
    cpu_state = {k: v.detach().cpu() for k, v in ctrl.policy_net.state_dict().items()}
    # Force deterministic action sequence [0 (stay 5s), 1 (switch 18s)] via mocked act
    seq_actions = [0, 1, 0, 1]
    monkeypatch.setattr(DQNController, "act", lambda self, o, i=None: seq_actions.pop(0))

    tasks = [
        {
            "scenario": "normal",
            "seed": 101,
            "sim_max_time": 120,
            "use_libsumo": True,
            "signal_mode": "split",
            "route_file": "route_a.rou.xml",
            "policy_state_dict": cpu_state,
            "epsilon": 0.0,
            "gamma": 0.92,
            "max_red_time": 120.0,
            "reward_scale": 0.05,
            "switch_penalty": 6.0,
            "training": True,
            "fast_train_mode": True,
        },
        {
            "scenario": "normal",
            "seed": 102,
            "sim_max_time": 120,
            "use_libsumo": True,
            "signal_mode": "split",
            "route_file": "route_b.rou.xml",
            "policy_state_dict": cpu_state,
            "epsilon": 0.0,
            "gamma": 0.92,
            "max_red_time": 120.0,
            "reward_scale": 0.05,
            "switch_penalty": 6.0,
            "training": True,
            "fast_train_mode": True,
        },
    ]

    results = _rollout_dqn_batch_worker(tasks)
    assert len(results) == 2
    assert len(env_inits) == 1
    assert env_inits[0]["fast_train_mode"] is True
    assert reset_calls == [(101, {"scenario": "route_a.rou.xml"}), (102, {"scenario": "route_b.rou.xml"})]
    assert close_calls == 1

    tr_stay, tr_switch = results[0]["transitions"]
    assert np.isclose(tr_stay[5], 0.92, atol=1e-6)
    assert np.isclose(tr_switch[5], 0.92 ** (18.0 / 5.0), atol=1e-6)
    expected_stay_rew = _compute_q_learning_reward(
        info0, info1, action=0, prev_phase=0, switch_penalty=6.0, reward_scale=0.05, dt=5.0, gamma=0.92, dt_stay=5.0
    )
    expected_switch_rew = _compute_q_learning_reward(
        info1, info2, action=1, prev_phase=0, switch_penalty=6.0, reward_scale=0.05, dt=18.0, gamma=0.92, dt_stay=5.0
    )
    assert np.isclose(tr_stay[2], expected_stay_rew, atol=1e-6)
    assert np.isclose(tr_switch[2], expected_switch_rew, atol=1e-6)


def test_36d_phase_slicing_and_pending_holding_reward_and_stale_cache(tmp_path, monkeypatch):
    """Regression: 36D obs[32:36] never aliases phase; holding_pen charges pending; stale cache invalidates."""
    import json
    import experiments.train_agents as ta

    # 1. Phase slicing on 36D with high pending at obs[32:36] must still read obs[24:28]
    obs36 = np.zeros(36, dtype=np.float32)
    obs36[24:28] = [0.0, 1.0, 0.0, 0.0]  # phase 1
    obs36[28:31] = [0.70, 0.25, 0.05]
    obs36[31] = 0.25
    obs36[32:36] = [0.0, 0.0, 0.0, 0.95]  # high W pending (must NOT be misread as phase 3)
    dqn = DQNController(obs_dim=36, signal_mode="symmetric", training=False, seed=42)
    ql = QLearningController(obs_dim=36, signal_mode="symmetric", training=False, seed=42)
    assert dqn._infer_prev_phase(obs36, None) == 1
    assert ql._get_current_phase(obs36, None) == 1

    # 2. Semi-MDP reward charges steady pending backlog via holding_pen (same rate as in-network PCU)
    info_lo = {"lane_queues_pcu": {"N2J0_1": 10.0}, "lane_queues": {"N2J0_1": 10}, "pending_vehicles_end": 0}
    info_hi = {"lane_queues_pcu": {"N2J0_1": 10.0}, "lane_queues": {"N2J0_1": 10}, "pending_vehicles_end": 100}
    r_lo = _compute_q_learning_reward(info_lo, info_lo, action=0, prev_phase=0, dt=5.0, gamma=0.92, dt_stay=5.0)
    r_hi = _compute_q_learning_reward(info_hi, info_hi, action=0, prev_phase=0, dt=5.0, gamma=0.92, dt_stay=5.0)
    assert r_hi < r_lo, f"Steady pending backlog must incur strictly lower reward ({r_hi} vs {r_lo})"

    # 3. Stale config_fingerprint cache must be rejected and re-measured
    stale_file = tmp_path / "fixed_time_val_baseline_symmetric.json"
    stale_file.write_text(json.dumps({
        "topology": "3x3",
        "signal_mode": "symmetric",
        "sim_max_time": 3600,
        "scenarios": ["normal", "peak"],
        "validation_seeds": [9001, 9002],
        "config_fingerprint": "stale_old_hash_3_2m",
        "runs": [
            {"scenario": "normal", "seed": 9001, "system_avg_wait_s": 999.0, "throughput_veh_h": 1000.0},
            {"scenario": "peak", "seed": 9001, "system_avg_wait_s": 999.0, "throughput_veh_h": 1000.0},
        ],
    }), encoding="utf-8")

    class _FakePool:
        def __init__(self, max_workers=1):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def map(self, fn, tasks):
            return [
                {"scenario": t["scenario"], "seed": t["seed"], "system_avg_wait_s": 120.0, "throughput_veh_h": 6500.0}
                for t in tasks
            ]

    monkeypatch.setattr(ta, "ProcessPoolExecutor", _FakePool)
    monkeypatch.setattr(ta, "get_cached_route_file", lambda *a, **kw: "dummy.rou.xml")
    fresh = measure_fixed_time_baseline(
        signal_mode="symmetric",
        scenarios=["normal", "peak"],
        sim_max_time=3600,
        baseline_cache_path=str(stale_file),
        topology="3x3",
    )
    assert np.isclose(fresh["mean_system_avg_wait_s"], 120.0)
    assert fresh["config_fingerprint"] != "stale_old_hash_3_2m"


def test_q_candidate_restricted_bellman_double_q_and_symmetry():
    """Verify candidate-restricted Bellman updates ignore starvation overrides and symmetry swaps are involutions."""
    from experiments.train_agents import (
        _double_bellman_update_q_tables,
        _q_state_legal_candidates,
        _swap_dqn_obs_180,
        _swap_dqn_obs_ns_ew,
        _swap_dqn_obs_straight_left,
        _swap_q_state_ns_ew,
    )

    # State s with curr_ph=0, max_ph=1 -> legal candidates are strictly (0, 1)
    s_src = (0 * 4 + 1) * 54
    # Next state s_next with curr_ph=1, max_ph=2 -> legal candidates are strictly (1, 2)
    s_next = (1 * 4 + 2) * 54
    assert _q_state_legal_candidates(s_src) == (0, 1)
    assert _q_state_legal_candidates(s_next) == (1, 2)
    assert _q_state_legal_candidates((2 * 4 + 2) * 54) is None

    ctrl = QLearningController(learning_rate=0.5, min_learning_rate=0.1, lr_decay_rate=0.0, discount_factor=0.90)
    # Poison non-candidate action 3 at s_next with a spuriously high Q-value
    ctrl.visit_counts[s_next, 1] = 10
    ctrl.q_table[s_next, 1] = -8.0
    ctrl.visit_counts[s_next, 3] = 1  # illegal starvation override at s_next
    ctrl.q_table[s_next, 3] = 0.5

    transitions = [
        (s_src, 3, -1.0, s_next, False, 0.90),  # illegal starvation override at s_src -> must be skipped
        (s_src, 1, -1.0, s_next, False, 0.90),  # legal switch 0 -> 1 -> must bootstrap from action 1 (-8.0), NOT 3 (+0.5)
    ]
    _bellman_update_q_table(ctrl, transitions, update_visits=True, restrict_candidates=True)
    assert ctrl.visit_counts[s_src, 3] == 0
    assert float(ctrl.q_table[s_src, 3]) == 0.0
    assert ctrl.visit_counts[s_src, 1] == 1
    # Target = -1.0 + 0.9 * (-8.0) = -8.2; alpha=0.5 -> Q(s_src, 1) = -4.1 (would be -0.275 if poisoned by action 3!)
    assert np.isclose(float(ctrl.q_table[s_src, 1]), -4.1, atol=1e-4)

    # Double Q-Learning twin-table backup respects candidate restriction and skips illegal actions
    ctrl2 = QLearningController(learning_rate=0.5, min_learning_rate=0.1, lr_decay_rate=0.0, discount_factor=0.90)
    q_a = np.zeros_like(ctrl2.q_table, dtype=np.float64)
    q_b = np.zeros_like(ctrl2.q_table, dtype=np.float64)
    ctrl2.visit_counts[s_next, 1] = 10
    q_a[s_next, 1] = -8.0
    q_b[s_next, 1] = -8.0
    ctrl2.visit_counts[s_next, 3] = 1
    q_a[s_next, 3] = 0.5
    q_b[s_next, 3] = 0.5
    rng = np.random.default_rng(7)
    _double_bellman_update_q_tables(
        ctrl2, q_a, q_b, transitions, rng, update_visits=True, restrict_candidates=True
    )
    assert ctrl2.visit_counts[s_src, 3] == 0
    assert ctrl2.visit_counts[s_src, 1] == 1
    assert np.isclose(0.5 * (q_a[s_src, 1] + q_b[s_src, 1]), -2.05, atol=1e-4)

    # Symmetry swaps must be exact involutions across all 864 states and 36D observations
    for st in range(QLearningController.NUM_STATES):
        assert _swap_q_state_ns_ew(_swap_q_state_ns_ew(st)) == st
    obs = np.arange(36, dtype=np.float32)
    swapped = _swap_dqn_obs_ns_ew(obs)
    assert np.allclose(_swap_dqn_obs_ns_ew(swapped), obs)
    assert np.allclose(swapped[0:6], obs[6:12])
    assert np.allclose(swapped[24:26], obs[26:28])
    assert np.allclose(swapped[32:34], obs[34:36])

    swapped_sl = _swap_dqn_obs_straight_left(obs)
    assert np.allclose(_swap_dqn_obs_straight_left(swapped_sl), obs)
    assert swapped_sl[1] == obs[2] and swapped_sl[8] == obs[7] and swapped_sl[24] == obs[25]
    swapped_180 = _swap_dqn_obs_180(obs)
    assert np.allclose(_swap_dqn_obs_180(swapped_180), obs)
    assert np.allclose(swapped_180[0:3], obs[3:6]) and swapped_180[34] == obs[35]

    # Rate-normalized reward must favor switching (18s) over staying on an empty phase (5s) even under oversaturation
    from experiments.train_agents import _compute_semi_mdp_reward
    prev_over = {"lane_queues_pcu": {"N2J0_1": 100.0}, "lane_queues": {"N2J0_1": 100}, "pending_vehicles_end": 200}
    next_stay_empty = {"lane_queues_pcu": {"N2J0_1": 117.5}, "lane_queues": {"N2J0_1": 117}, "pending_vehicles_end": 200, "step_yellow_time_s": 0.0}
    next_switch_full = {"lane_queues_pcu": {"N2J0_1": 118.0}, "lane_queues": {"N2J0_1": 118}, "pending_vehicles_end": 200, "step_yellow_time_s": 3.0}
    r_stay_rn = _compute_semi_mdp_reward(prev_over, next_stay_empty, action=0, prev_phase=0, dt=5.0, switch_penalty=4.0, holding_weight=0.005, rate_normalize=True)
    r_sw_rn = _compute_semi_mdp_reward(prev_over, next_switch_full, action=1, prev_phase=0, dt=18.0, switch_penalty=4.0, holding_weight=0.005, rate_normalize=True)
    assert r_sw_rn > r_stay_rn, f"Rate-normalized reward must prefer switching off empty phase ({r_sw_rn} vs {r_stay_rn})"

    # Lyapunov quadratic potential must prefer clearing a 2-lane overloaded bottleneck (EW_LEFT) over 6-lane light NS_STRAIGHT
    prev_5x3 = {
        "lane_queues_pcu": {
            "N2J0_1": 15.0, "N2J0_2": 15.0, "N2J0_3": 15.0, "N2J0_4": 5.0,
            "S2J0_1": 15.0, "S2J0_2": 15.0, "S2J0_3": 15.0, "S2J0_4": 5.0,
            "E2J0_1": 10.0, "E2J0_2": 35.0, "W2J0_1": 10.0, "W2J0_2": 35.0,
        },
        "pending_vehicles_end": 600,
        "pending_by_direction": {"N": 0, "S": 0, "E": 300, "W": 300},
    }
    next_serve_ns = {
        "lane_queues_pcu": {
            "N2J0_1": 10.0, "N2J0_2": 10.0, "N2J0_3": 10.0, "N2J0_4": 5.0,
            "S2J0_1": 10.0, "S2J0_2": 10.0, "S2J0_3": 10.0, "S2J0_4": 5.0,
            "E2J0_1": 10.0, "E2J0_2": 35.0, "W2J0_1": 10.0, "W2J0_2": 35.0,
        },
        "pending_vehicles_end": 612,
        "pending_by_direction": {"N": 0, "S": 0, "E": 306, "W": 306},
        "step_yellow_time_s": 0.0,
    }
    next_serve_ew = {
        "lane_queues_pcu": {
            "N2J0_1": 18.0, "N2J0_2": 18.0, "N2J0_3": 18.0, "N2J0_4": 6.0,
            "S2J0_1": 18.0, "S2J0_2": 18.0, "S2J0_3": 18.0, "S2J0_4": 6.0,
            "E2J0_1": 10.0, "E2J0_2": 25.0, "W2J0_1": 10.0, "W2J0_2": 25.0,
        },
        "pending_vehicles_end": 560,
        "pending_by_direction": {"N": 0, "S": 0, "E": 280, "W": 280},
        "step_yellow_time_s": 3.0,
    }
    r_ns = _compute_semi_mdp_reward(prev_5x3, next_serve_ns, action=0, prev_phase=0, dt=5.0, switch_penalty=5.0, holding_weight=0.0, pending_weight=0.85, rate_normalize=True, quad_weight=0.08)
    r_ew = _compute_semi_mdp_reward(prev_5x3, next_serve_ew, action=3, prev_phase=0, dt=18.0, switch_penalty=5.0, holding_weight=0.0, pending_weight=0.85, rate_normalize=True, quad_weight=0.08)
    assert r_ew > r_ns, f"Lyapunov reward must prioritize overloaded EW_LEFT bottleneck over light NS_STRAIGHT ({r_ew} vs {r_ns})"

    # Decoupled Lyapunov potential must treat N (4 controlled lanes) and E (2 controlled lanes) pending identically
    from experiments.train_agents import _controlled_lyapunov_potential
    base_lanes_5x3 = {
        "N2J0_1": 10.0, "N2J0_2": 10.0, "N2J0_3": 10.0, "N2J0_4": 10.0,
        "S2J0_1": 10.0, "S2J0_2": 10.0, "S2J0_3": 10.0, "S2J0_4": 10.0,
        "E2J0_1": 10.0, "E2J0_2": 10.0, "W2J0_1": 10.0, "W2J0_2": 10.0,
    }
    pot_n = _controlled_lyapunov_potential(
        {"lane_total_pcu": base_lanes_5x3, "pending_vehicles_end": 200, "pending_by_direction": {"N": 200, "S": 0, "E": 0, "W": 0}},
        pending_weight=0.85, quad_weight=0.08, use_total_in_network=True, decouple_pending=True, pending_quad_weight=0.015,
    )
    pot_e = _controlled_lyapunov_potential(
        {"lane_total_pcu": base_lanes_5x3, "pending_vehicles_end": 200, "pending_by_direction": {"N": 0, "S": 0, "E": 200, "W": 0}},
        pending_weight=0.85, quad_weight=0.08, use_total_in_network=True, decouple_pending=True, pending_quad_weight=0.015,
    )
    assert np.isclose(pot_n, pot_e, atol=1e-6), f"Decoupled pending potential must be lane-count invariant ({pot_n} vs {pot_e})"

    # Exact Semi-MDP discounted integral must eliminate finite-horizon skip bias for constant queue-growth rates
    g = 0.92
    disc_sum = (1.0 - g ** (18.0 / 5.0)) / (1.0 - g)
    info_0 = {"lane_total_pcu": {"N2J0_1": 20.0}, "pending_vehicles_end": 0}
    info_5 = {"lane_total_pcu": {"N2J0_1": 25.0}, "pending_vehicles_end": 0, "step_yellow_time_s": 0.0}
    info_18 = {"lane_total_pcu": {"N2J0_1": 38.0}, "pending_vehicles_end": 0, "step_yellow_time_s": 0.0}
    r_5 = _compute_semi_mdp_reward(info_0, info_5, action=0, prev_phase=0, dt=5.0, gamma=g, switch_penalty=8.0, reward_scale=0.02, holding_weight=0.0, use_total_in_network_delta=True, exact_semimdp_integral=True)
    r_18 = _compute_semi_mdp_reward(info_0, info_18, action=1, prev_phase=0, dt=18.0, gamma=g, switch_penalty=8.0, reward_scale=0.02, holding_weight=0.0, use_total_in_network_delta=True, exact_semimdp_integral=True)
    assert np.isclose(r_18 - disc_sum * r_5, -8.0 * 0.02, atol=1e-6), f"Exact Semi-MDP integral violated ({r_18} vs {disc_sum * r_5})"

    # Symmetric cross-coupled Lyapunov potential (pending_cross_divisor=4.0) must give identical
    # instantaneous stop-line marginal reward for 1 PCU discharged on N (4 lanes) vs E (2 lanes)
    # under equal pending backlog, avoiding 4-lane vs 2-lane distortion while keeping shockwave-free urgency.
    n_base = {"lane_total_pcu": dict(base_lanes_5x3), "pending_vehicles_end": 200, "pending_by_direction": {"N": 200, "S": 0, "E": 0, "W": 0}}
    n_drop = {"lane_total_pcu": {**base_lanes_5x3, "N2J0_4": 9.0}, "pending_vehicles_end": 200, "pending_by_direction": {"N": 200, "S": 0, "E": 0, "W": 0}}
    e_base = {"lane_total_pcu": dict(base_lanes_5x3), "pending_vehicles_end": 200, "pending_by_direction": {"N": 0, "S": 0, "E": 200, "W": 0}}
    e_drop = {"lane_total_pcu": {**base_lanes_5x3, "E2J0_2": 9.0}, "pending_vehicles_end": 200, "pending_by_direction": {"N": 0, "S": 0, "E": 200, "W": 0}}
    dpsi_n = _controlled_lyapunov_potential(n_base, pending_weight=0.85, quad_weight=0.06, use_total_in_network=True, pending_quad_weight=0.025, pending_cross_divisor=4.0) - _controlled_lyapunov_potential(n_drop, pending_weight=0.85, quad_weight=0.06, use_total_in_network=True, pending_quad_weight=0.025, pending_cross_divisor=4.0)
    dpsi_e = _controlled_lyapunov_potential(e_base, pending_weight=0.85, quad_weight=0.06, use_total_in_network=True, pending_quad_weight=0.025, pending_cross_divisor=4.0) - _controlled_lyapunov_potential(e_drop, pending_weight=0.85, quad_weight=0.06, use_total_in_network=True, pending_quad_weight=0.025, pending_cross_divisor=4.0)
    assert np.isclose(dpsi_n, dpsi_e, atol=1e-6), f"Cross-coupled stop-line marginal gain must be symmetric ({dpsi_n} vs {dpsi_e})"
    assert dpsi_e > 1.0 + 0.06 * 10.0, "Cross-coupled stop-line marginal gain must include instantaneous pending urgency"

    # Movement-mean Lyapunov potential must treat 3-lane N_S and 1-lane N_L / E_L identically per unit per-lane drop
    ns_s_drop = {"lane_total_pcu": {**base_lanes_5x3, "N2J0_1": 9.0, "N2J0_2": 9.0, "N2J0_3": 9.0}, "pending_vehicles_end": 200, "pending_by_direction": {"N": 200, "S": 0, "E": 0, "W": 0}}
    dpsi_mv_ns_s = _controlled_lyapunov_potential(n_base, pending_weight=0.85, quad_weight=0.06, use_total_in_network=True, pending_cross_divisor=2.5, use_movement_mean=True) - _controlled_lyapunov_potential(ns_s_drop, pending_weight=0.85, quad_weight=0.06, use_total_in_network=True, pending_cross_divisor=2.5, use_movement_mean=True)
    dpsi_mv_ns_l = _controlled_lyapunov_potential(n_base, pending_weight=0.85, quad_weight=0.06, use_total_in_network=True, pending_cross_divisor=2.5, use_movement_mean=True) - _controlled_lyapunov_potential(n_drop, pending_weight=0.85, quad_weight=0.06, use_total_in_network=True, pending_cross_divisor=2.5, use_movement_mean=True)
    dpsi_mv_ew_l = _controlled_lyapunov_potential(e_base, pending_weight=0.85, quad_weight=0.06, use_total_in_network=True, pending_cross_divisor=2.5, use_movement_mean=True) - _controlled_lyapunov_potential(e_drop, pending_weight=0.85, quad_weight=0.06, use_total_in_network=True, pending_cross_divisor=2.5, use_movement_mean=True)
    assert np.isclose(dpsi_mv_ns_s, dpsi_mv_ns_l, atol=1e-6), f"Movement-mean must equalize 3-lane N_S vs 1-lane N_L ({dpsi_mv_ns_s} vs {dpsi_mv_ns_l})"
    assert np.isclose(dpsi_mv_ns_l, dpsi_mv_ew_l, atol=1e-6), f"Movement-mean must equalize N_L vs E_L ({dpsi_mv_ns_l} vs {dpsi_mv_ew_l})"


def test_n_step_semi_mdp_dqn_transitions():
    """Verify Semi-MDP n-step return aggregation compounds variable gamma_eff accurately."""
    from experiments.train_agents import _compute_n_step_dqn_transitions

    o0 = np.full(36, 0.0, dtype=np.float32)
    o1 = np.full(36, 0.1, dtype=np.float32)
    o2 = np.full(36, 0.2, dtype=np.float32)
    o3 = np.full(36, 0.3, dtype=np.float32)
    raw = [
        (o0, 0, -1.0, o1, False, 0.96),
        (o1, 1, -2.0, o2, False, 0.86),
        (o2, 1, -3.0, o3, True, 0.96),
    ]
    n3 = _compute_n_step_dqn_transitions(raw, n_step=3)
    assert len(n3) == 3
    # Transition 0: r = -1 + 0.96*(-2) + 0.96*0.86*(-3), gamma = 0.96*0.86*0.96, next_obs = o3, done = True
    exp_r0 = -1.0 + 0.96 * (-2.0) + 0.96 * 0.86 * (-3.0)
    exp_g0 = 0.96 * 0.86 * 0.96
    assert np.isclose(n3[0][2], exp_r0, atol=1e-6)
    assert np.isclose(n3[0][5], exp_g0, atol=1e-6)
    assert np.allclose(n3[0][3], o3)
    assert n3[0][4] is True
    # Transition 1: r = -2 + 0.86*(-3), gamma = 0.86*0.96
    assert np.isclose(n3[1][2], -2.0 + 0.86 * (-3.0), atol=1e-6)
    assert np.isclose(n3[1][5], 0.86 * 0.96, atol=1e-6)
    # n_step=1 returns identical transitions
    assert _compute_n_step_dqn_transitions(raw, n_step=1) == raw


def test_bottleneck_pending_cross_potential_monotonic_and_targeted():
    """Verify bottleneck-targeted pending cross-term is strictly monotonic, lane-count invariant, and targets max lane."""
    from experiments.train_agents import _controlled_lyapunov_potential

    base_5x3 = {
        "N2J0_1": 15.0, "N2J0_2": 15.0, "N2J0_3": 15.0, "N2J0_4": 50.0,
        "S2J0_1": 15.0, "S2J0_2": 15.0, "S2J0_3": 15.0, "S2J0_4": 50.0,
        "E2J0_1": 10.0, "E2J0_2": 50.0, "W2J0_1": 10.0, "W2J0_2": 50.0,
    }
    kw = dict(pending_weight=0.85, quad_weight=0.06, use_total_in_network=True, decouple_pending=True, pending_quad_weight=0.015, bottleneck_pending_cross_weight=0.08)

    # 1. Lane-count invariance: N (4 lanes, max=50) and E (2 lanes, max=50) get identical marginal reward per PCU discharged on bottleneck lane
    n_base = {"lane_total_pcu": dict(base_5x3), "pending_vehicles_end": 200, "pending_by_direction": {"N": 200, "S": 0, "E": 0, "W": 0}}
    n_drop = {"lane_total_pcu": {**base_5x3, "N2J0_4": 45.0}, "pending_vehicles_end": 200, "pending_by_direction": {"N": 200, "S": 0, "E": 0, "W": 0}}
    e_base = {"lane_total_pcu": dict(base_5x3), "pending_vehicles_end": 200, "pending_by_direction": {"N": 0, "S": 0, "E": 200, "W": 0}}
    e_drop_l = {"lane_total_pcu": {**base_5x3, "E2J0_2": 45.0}, "pending_vehicles_end": 200, "pending_by_direction": {"N": 0, "S": 0, "E": 200, "W": 0}}
    e_drop_s = {"lane_total_pcu": {**base_5x3, "E2J0_1": 5.0}, "pending_vehicles_end": 200, "pending_by_direction": {"N": 0, "S": 0, "E": 200, "W": 0}}

    gain_nl = _controlled_lyapunov_potential(n_base, **kw) - _controlled_lyapunov_potential(n_drop, **kw)
    gain_el = _controlled_lyapunov_potential(e_base, **kw) - _controlled_lyapunov_potential(e_drop_l, **kw)
    gain_es = _controlled_lyapunov_potential(e_base, **kw) - _controlled_lyapunov_potential(e_drop_s, **kw)
    assert np.isclose(gain_nl, gain_el, atol=1e-6), f"NS_LEFT and EW_LEFT must have identical bottleneck urgency ({gain_nl} vs {gain_el})"
    assert gain_el > 3.0 * gain_es > 0.0, f"EW_LEFT bottleneck must dominate light EW_STRAIGHT while staying monotonic ({gain_el} vs {gain_es})"






