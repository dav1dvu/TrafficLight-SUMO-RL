"""Unit and Integration Tests for Traffic Signal Controllers (5x3/40D FixedTime + 36D legacy).

Verifies:
  1. Initialization and valid action generation in [0, 1, 2, 3] for all 4 controllers
     (FixedTimeController 40D on 5x3; MaxPressure, QLearning, DQN 36D legacy).
  2. FixedTimeController 5x3 presets (split/symmetric x normal/peak), >= 15s phase hold,
     yellow-time subtraction, and info=None / missing step_time fallback.
  3. MaxPressureController 14-lane topology, bus_pcu=2.0, and min_green=15s enforcement (36D legacy).
  4. Tabular Q-Learning 36D discretization, bus_pcu=2.0, visit_counts masking, and Semi-MDP gamma_eff.
  5. DQNController 36D input, gradient step, and checkpoint save/load.
  6. 100-step simulation execution on 5x3 SumoIntersectionEnv for FixedTimeController (split & symmetric)
     and non-5-multiple green hold verification.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from controllers.dqn import DQNController
from controllers.fixed_time import FixedTimeController
from controllers.max_pressure import MaxPressureController
from controllers.q_learning import QLearningController
from env.sumo_env import SumoIntersectionEnv


@pytest.fixture
def dummy_obs() -> np.ndarray:
    """Generate a reproducible dummy observation vector of shape (36,)."""
    rng = np.random.default_rng(42)
    obs = rng.uniform(0.0, 0.5, size=(36,)).astype(np.float32)
    obs[28:32] = [1.0, 0.0, 0.0, 0.0]
    obs[32:35] = [0.80, 0.15, 0.05]
    obs[35] = 0.25
    return obs


@pytest.fixture
def dummy_info() -> dict:
    """Generate mock 5x2 environment telemetry with 14 incoming/outgoing lanes."""
    lane_queues = {
        "N2J0_0": 2, "N2J0_1": 3, "N2J0_2": 1, "N2J0_3": 1, "N2J0_4": 1,
        "S2J0_0": 1, "S2J0_1": 2, "S2J0_2": 0, "S2J0_3": 1, "S2J0_4": 1,
        "E2J0_0": 4, "E2J0_1": 3,
        "W2J0_0": 1, "W2J0_1": 1,
    }
    lane_queues_pcu = {k: float(v) * 0.45 for k, v in lane_queues.items()}
    outflow_lane_counts = {
        "J02N_0": 1, "J02N_1": 0, "J02N_2": 0, "J02N_3": 0, "J02N_4": 0,
        "J02S_0": 2, "J02S_1": 1, "J02S_2": 0, "J02S_3": 0, "J02S_4": 0,
        "J02E_0": 0, "J02E_1": 1,
        "J02W_0": 1, "J02W_1": 0,
    }
    outflow_lane_pcu = {k: float(v) * 0.45 for k, v in outflow_lane_counts.items()}
    return {
        "step_time": 25.0,
        "current_action": 0,
        "current_phase_name": "NS_STRAIGHT",
        "total_queue": sum(lane_queues.values()),
        "total_queue_pcu": round(sum(lane_queues_pcu.values()), 2),
        "active_motorcycles": 16,
        "active_cars": 3,
        "active_buses": 1,
        "lane_queues": lane_queues,
        "lane_queues_pcu": lane_queues_pcu,
        "outflow_lane_counts": outflow_lane_counts,
        "outflow_lane_pcu": outflow_lane_pcu,
    }


# -----------------------------------------------------------------------------
# 1. Initialization and Action Contract Tests
# -----------------------------------------------------------------------------


def test_controllers_initialization_and_actions(dummy_obs, dummy_info):
    """Verify FixedTimeController uses 40D obs while non-migrated controllers use 36D obs."""
    ft_ctrl = FixedTimeController()
    assert ft_ctrl.obs_dim == 40, "FixedTimeController obs_dim must be 40"
    ft_ctrl.reset()
    ft_obs = np.zeros(40, dtype=np.float32)
    ft_action = ft_ctrl.act(ft_obs, dummy_info)
    assert isinstance(ft_action, (int, np.integer)), "FixedTimeController action is not an integer"
    assert ft_action in [0, 1, 2, 3], f"FixedTimeController returned invalid action {ft_action}"

    legacy_controllers = [
        MaxPressureController(),
        QLearningController(training=False, seed=42),
        DQNController(training=False, seed=42),
    ]

    for ctrl in legacy_controllers:
        assert ctrl.obs_dim == 36, f"{ctrl.__class__.__name__} obs_dim must be 36"
        ctrl.reset()
        action = ctrl.act(dummy_obs, dummy_info)
        assert isinstance(action, (int, np.integer)), f"{ctrl.__class__.__name__} action is not an integer"
        assert action in [0, 1, 2, 3], f"{ctrl.__class__.__name__} returned invalid action {action}"


def test_fixed_time_webster_default_durations():
    """Verify FixedTimeController 40D defaults and 5x3 signal_mode/traffic_regime presets."""
    ctrl = FixedTimeController()
    assert ctrl.obs_dim == 40
    assert ctrl.signal_mode == "split"
    assert ctrl.traffic_regime == "normal"
    assert ctrl.phase_durations == {0: 25.0, 1: 35.0, 2: 25.0, 3: 35.0}

    assert FixedTimeController(signal_mode="split_4phase", traffic_regime="peak").phase_durations == {
        0: 30.0, 1: 50.0, 2: 30.0, 3: 50.0,
    }
    assert FixedTimeController(signal_mode="symmetric", traffic_regime="normal").phase_durations == {
        0: 30.0, 1: 20.0, 2: 15.0, 3: 50.0,
    }
    assert FixedTimeController(signal_mode="symmetric_4phase", traffic_regime="peak").phase_durations == {
        0: 35.0, 1: 20.0, 2: 15.0, 3: 55.0,
    }

    # Backward-compatible green_times & min_green enforcement
    compat = FixedTimeController(green_times=[10.0, 20.0, 25.0, 30.0], min_green=15.0)
    assert compat.phase_durations == {0: 15.0, 1: 20.0, 2: 25.0, 3: 30.0}


def test_fixed_time_phase_progression_and_min_green():
    """Verify FixedTimeController cycles phases and never switches before 15s."""
    ctrl = FixedTimeController(
        phase_durations={0: 30.0, 1: 20.0, 2: 30.0, 3: 20.0},
        default_delta_time=5.0,
    )
    ctrl.reset()
    zero_obs = np.zeros(40, dtype=np.float32)

    assert ctrl.act(zero_obs, info={"step_time": 0.0}) == 0
    assert ctrl.act(zero_obs, info={"step_time": 10.0}) == 0
    assert ctrl.act(zero_obs, info={"step_time": 25.0}) == 0
    assert ctrl.act(zero_obs, info={"step_time": 30.0}) == 1
    assert ctrl.act(zero_obs, info={"step_time": 50.0}) == 2
    assert ctrl.act(zero_obs, info={"step_time": 80.0}) == 3
    assert ctrl.act(zero_obs, info={"step_time": 100.0}) == 0

    # Even if a custom phase duration < 15s is passed, min_green=15s must prevent early switch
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
    zero_obs = np.zeros(40, dtype=np.float32)

    # Start at t=0 -> phase 0
    assert ctrl.act(zero_obs, info={"step_time": 0.0, "step_yellow_time_s": 0.0}) == 0
    # After 18s elapsed with 3s yellow, only 15s green elapsed (< 18s): must hold phase 0
    assert ctrl.act(zero_obs, info={"step_time": 18.0, "step_yellow_time_s": 3.0}) == 0
    # After another 5s (20s green >= 18s): must switch to phase 1
    assert ctrl.act(zero_obs, info={"step_time": 23.0, "step_yellow_time_s": 0.0}) == 1
    # Transition into phase 1 took 3s yellow + 15s min_green = 18s total (t=41s, yellow=3s -> 15s green < 18s)
    assert ctrl.act(zero_obs, info={"step_time": 41.0, "step_yellow_time_s": 3.0}) == 1
    # After another 5s (20s green >= 18s): must switch to phase 2
    assert ctrl.act(zero_obs, info={"step_time": 46.0, "step_yellow_time_s": 0.0}) == 2


def test_fixed_time_act_fallback_when_info_none_or_missing_step_time():
    """Verify FixedTimeController.act() falls back to default_delta_time when info or step_time is missing."""
    ctrl = FixedTimeController(
        phase_durations={0: 20.0, 1: 20.0, 2: 20.0, 3: 20.0},
        default_delta_time=5.0,
    )
    ctrl.reset()
    zero_obs = np.zeros(40, dtype=np.float32)

    # info=None adds default_delta_time=5.0s per call -> switches at 4th call (20.0s)
    assert ctrl.act(zero_obs, None) == 0
    assert ctrl.act(zero_obs, None) == 0
    assert ctrl.act(zero_obs, None) == 0
    assert ctrl.act(zero_obs, None) == 1

    # Missing step_time with step_yellow_time_s=3.0 adds max(0, 5.0 - 3.0)=2.0s
    assert ctrl.act(zero_obs, {"step_yellow_time_s": 3.0}) == 1
    assert np.isclose(ctrl.time_in_phase, 2.0)


def test_fixed_time_non_multiple_durations_in_sumo_env():
    """Verify env.current_phase_time at phase transition is >= configured non-5-multiple green time."""
    durations = {0: 18.0, 1: 22.0, 2: 18.0, 3: 22.0}
    env = SumoIntersectionEnv(
        net_file="net/intersection.net.xml",
        route_file="scenarios/scenario_normal.rou.xml",
        add_file="net/mixed_vehicles.add.xml",
        use_gui=False,
        use_libsumo=True,
        sim_max_time=300,
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        lateral_resolution=0.8,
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
    """Verify FixedTimeController 40D save/load roundtrip and 5x3 SumoIntersectionEnv rollout."""
    ft_ctrl = FixedTimeController(signal_mode="symmetric", traffic_regime="peak")
    ft_file = str(tmp_path / "fixed_time_5x3.json")
    ft_ctrl.save(ft_file)

    ft_loaded = FixedTimeController()
    ft_loaded.load(ft_file)
    assert ft_loaded.obs_dim == 40
    assert ft_loaded.signal_mode == "symmetric"
    assert ft_loaded.traffic_regime == "peak"
    assert ft_loaded.phase_durations == {0: 35.0, 1: 20.0, 2: 15.0, 3: 55.0}

    for mode in ("split", "symmetric"):
        env = SumoIntersectionEnv(
            net_file="net/intersection.net.xml",
            route_file="scenarios/scenario_normal.rou.xml",
            add_file="net/mixed_vehicles.add.xml",
            use_gui=False,
            use_libsumo=True,
            sim_max_time=300,
            delta_time=5,
            yellow_time=3,
            min_green_time=15,
            lateral_resolution=0.8,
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
                assert obs.shape == (40,)
                assert info["collisions"] == 0
                assert info["teleports"] == 0
                if term or trunc:
                    break
        finally:
            env.close()


def test_max_pressure_topology_links():
    """Verify MaxPressureController lane topology reflects 14 lanes, RTOR exclusion on Phase 0, and Split-Phasing."""
    ctrl = MaxPressureController()
    assert len(ctrl.ORDERED_INCOMING_LANES) == 14
    assert ctrl.PHASE_INCOMING_LANES[0] == [
        "N2J0_1", "N2J0_2", "N2J0_3",
        "S2J0_1", "S2J0_2", "S2J0_3",
    ]
    assert ctrl.PHASE_OUTGOING_LANES[0] == [
        "J02S_1", "J02S_2", "J02S_3",
        "J02N_1", "J02N_2", "J02N_3",
    ]
    assert ctrl.PHASE_INCOMING_LANES[1] == ["N2J0_4", "S2J0_4"]
    assert ctrl.PHASE_OUTGOING_LANES[1] == ["J02E_1", "J02W_1"]
    assert ctrl.PHASE_INCOMING_LANES[2] == ["E2J0_0", "E2J0_1"]
    assert ctrl.PHASE_OUTGOING_LANES[2] == ["J02N_0", "J02W_0", "J02W_1", "J02S_4"]
    assert ctrl.PHASE_INCOMING_LANES[3] == ["W2J0_0", "W2J0_1"]
    assert ctrl.PHASE_OUTGOING_LANES[3] == ["J02S_0", "J02E_0", "J02E_1", "J02N_4"]
    assert ctrl.min_green == 15.0
    assert ctrl.motorcycle_pcu == 0.25
    assert ctrl.car_pcu == 1.0
    assert ctrl.bus_pcu == 2.0


def test_max_pressure_logic_and_min_green_15s(dummy_obs):
    """Verify MaxPressureController enforces min_green=15s (holds at t=5s and t=10s)."""
    ctrl = MaxPressureController(min_green=15.0, default_delta_time=5.0)
    ctrl.reset()

    high_east_queues_pcu = {
        "N2J0_0": 0.0, "N2J0_1": 0.0, "N2J0_2": 0.0, "N2J0_3": 0.0, "N2J0_4": 0.0,
        "S2J0_0": 0.0, "S2J0_1": 0.0, "S2J0_2": 0.0, "S2J0_3": 0.0, "S2J0_4": 0.0,
        "E2J0_0": 25.0, "E2J0_1": 25.0,
        "W2J0_0": 0.0, "W2J0_1": 0.0,
    }

    # t=0: starts at phase 0
    act_0 = ctrl.act(dummy_obs, {"step_time": 0.0, "lane_queues_pcu": high_east_queues_pcu, "outflow_lane_pcu": {}})
    assert act_0 == 0

    # t=5s (< 15s): must hold phase 0
    act_1 = ctrl.act(dummy_obs, {"step_time": 5.0, "lane_queues_pcu": high_east_queues_pcu, "outflow_lane_pcu": {}})
    assert act_1 == 0, "MaxPressure switched before min_green=15s at t=5s"

    # t=10s (< 15s): must STILL hold phase 0
    act_2 = ctrl.act(dummy_obs, {"step_time": 10.0, "lane_queues_pcu": high_east_queues_pcu, "outflow_lane_pcu": {}})
    assert act_2 == 0, "MaxPressure switched before min_green=15s at t=10s"

    # t=15s (>= 15s): switches to phase 2 (EAST_ALL)
    act_3 = ctrl.act(dummy_obs, {"step_time": 15.0, "lane_queues_pcu": high_east_queues_pcu, "outflow_lane_pcu": {}})
    assert act_3 == 2, f"Expected EAST_ALL (phase 2), got {act_3}"


def test_q_learning_discretization_and_update(dummy_obs, dummy_info):
    """Verify QLearningController 36D discretization, bus_pcu=2.0, and Bellman update."""
    ctrl = QLearningController(learning_rate=0.2, discount_factor=0.98, epsilon=0.5, seed=42)
    ctrl.reset()

    assert ctrl.obs_dim == 36
    assert ctrl.bus_pcu == 2.0
    assert ctrl.NUM_STATES == 144

    state_idx = ctrl.discretize_state(dummy_obs, dummy_info)
    assert 0 <= state_idx < 144, f"State index {state_idx} out of range [0, 143]"

    # Low boundary: phase 0, zero queues -> state 0
    obs_low = np.zeros(36, dtype=np.float32)
    obs_low[28] = 1.0  # curr_ph = 0
    obs_low[32:35] = [0.80, 0.15, 0.05]
    assert ctrl.discretize_state(obs_low) == 0

    # High boundary: phase 3, massive NS_STRAIGHT demand, high WEST_ALL demand, 100% buses (pcu=2.0)
    obs_high = np.zeros(36, dtype=np.float32)
    obs_high[31] = 1.0  # curr_ph = 3 (WEST_ALL)
    obs_high[0:4] = 1.0  # massive N2J0 straight+right demand -> max_ph = 0
    obs_high[12:14] = 0.8  # massive W2J0 demand -> curr_bin = 2
    obs_high[34] = 1.0  # 100% buses (pcu=2.0)
    # curr_ph=3, max_ph=0 -> 3*4+0=12; curr_bin=2, gap_bin=2 => (12*3+2)*3+2 = 116
    assert ctrl.discretize_state(obs_high) == 116

    next_obs = dummy_obs * 0.8
    next_obs[28:32] = dummy_obs[28:32]
    next_obs[32:35] = dummy_obs[32:35]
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
    assert ctrl.q_table.shape == (144, 4)
    assert ctrl.visit_counts.shape == (144, 4)
    assert ctrl.visit_counts[state_idx, 0] == 1
    assert ctrl.q_table[state_idx, 0] != 0.0


def test_q_learning_pre_post_state_separation_and_compat():
    """Verify pre-step and post-step states remain distinct across 7/6/5-arg update calls."""
    pre_obs = np.zeros(36, dtype=np.float32)
    pre_obs[28] = 1.0  # phase 0
    pre_obs[33] = 1.0  # cars
    pre_info = {
        "current_action": 0,
        "lane_queues_pcu": {"E2J0_0": 20.0, "E2J0_1": 20.0},
    }

    post_obs = np.zeros(36, dtype=np.float32)
    post_obs[30] = 1.0  # switched to phase 2 (EAST_ALL)
    post_obs[33] = 1.0
    post_info = {
        "current_action": 2,
        "lane_queues_pcu": {"N2J0_1": 15.0, "S2J0_1": 15.0},
    }

    ctrl7 = QLearningController(training=True, seed=42)
    res7 = ctrl7.update(pre_obs, 2, -10.0, post_obs, False, pre_info, post_info)
    assert res7 is not None
    assert res7["state"] != res7["next_state"]

    ctrl6 = QLearningController(training=False, seed=42)
    _ = ctrl6.act(pre_obs, pre_info)
    res6 = ctrl6.update(pre_obs, 2, -10.0, post_obs, False, post_info)
    assert res6 is not None
    assert res6["state"] == res7["state"]
    assert res6["next_state"] == res7["next_state"]

    ctrl5 = QLearningController(training=True, seed=42)
    res5 = ctrl5.update(pre_obs, 2, -10.0, post_obs, False)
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
    )

    obs = np.zeros(36, dtype=np.float32)
    obs[28] = 1.0  # current_phase = 0
    obs[33] = 1.0  # cars
    info_high_east = {
        "current_action": 0,
        "lane_queues_pcu": {"E2J0_0": 15.0, "E2J0_1": 15.0},
    }

    # Unvisited state -> heuristic fallback chooses phase 2 (EAST_ALL)
    assert ctrl.act(obs, info_high_east) == 2

    s = ctrl.discretize_state(obs, info_high_east)
    ctrl.q_table[s, 0] = -15.0
    ctrl.visit_counts[s, 0] = 5
    assert ctrl.act(obs, info_high_east) == 0

    ctrl.q_table[s, 2] = -5.0
    ctrl.visit_counts[s, 2] = 3
    assert ctrl.act(obs, info_high_east) == 2

    next_obs = obs.copy()
    next_obs[28] = 0.0
    next_obs[30] = 1.0  # phase 2
    info_next = {
        "current_action": 2,
        "lane_queues_pcu": {"N2J0_1": 15.0, "S2J0_1": 10.0},
    }
    s_next = ctrl.discretize_state(next_obs, info_next)
    ctrl.q_table[s_next, 2] = -20.0
    ctrl.visit_counts[s_next, 2] = 4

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

    obs = np.zeros(36, dtype=np.float32)
    obs[28] = 1.0
    next_obs = np.zeros(36, dtype=np.float32)
    next_obs[29] = 1.0
    pre_info = {"current_action": 0, "lane_queues_pcu": {"N2J0_1": 2.0}}
    post_info = {"current_action": 1, "lane_queues_pcu": {"N2J0_4": 2.0}}

    res_stay = ctrl.update(obs, 0, -4.0, obs, False, pre_info, pre_info)
    assert res_stay is not None
    assert np.isclose(res_stay["gamma_eff"], 0.95, atol=1e-5)

    res_switch = ctrl.update(obs, 1, -4.0, next_obs, False, pre_info, post_info)
    assert res_switch is not None
    assert np.isclose(res_switch["gamma_eff"], 0.95 ** (18.0 / 5.0), atol=1e-5)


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


# -----------------------------------------------------------------------------
# 2. Checkpoint Save and Load Tests
# -----------------------------------------------------------------------------


def test_save_and_load_controllers(tmp_path, dummy_obs):
    """Verify save and load serialization for all controllers with 36D/15s defaults."""
    ft_ctrl = FixedTimeController(phase_durations={0: 35.0, 1: 15.0, 2: 20.0, 3: 20.0})
    ft_file = str(tmp_path / "fixed_time.json")
    ft_ctrl.save(ft_file)
    ft_loaded = FixedTimeController()
    ft_loaded.load(ft_file)
    assert ft_loaded.phase_durations[0] == 35.0
    assert ft_loaded.phase_durations[2] == 20.0

    mp_ctrl = MaxPressureController(min_green=15.0, motorcycle_pcu=0.3, bus_pcu=2.5)
    mp_file = str(tmp_path / "max_pressure.json")
    mp_ctrl.save(mp_file)
    mp_loaded = MaxPressureController()
    mp_loaded.load(mp_file)
    assert mp_loaded.min_green == 15.0
    assert mp_loaded.motorcycle_pcu == 0.3
    assert mp_loaded.bus_pcu == 2.5

    ql_ctrl = QLearningController(learning_rate=0.2, epsilon=0.42, seed=42)
    ql_ctrl.q_table[10, 2] = 42.5
    ql_ctrl.visit_counts[10, 2] = 7
    ql_file = str(tmp_path / "q_table.npz")
    ql_ctrl.save(ql_file)
    ql_loaded = QLearningController()
    ql_loaded.load(ql_file)
    assert np.isclose(ql_loaded.q_table[10, 2], 42.5)
    assert ql_loaded.visit_counts[10, 2] == 7

    dqn_ctrl = DQNController(obs_dim=36, lr=2e-3, epsilon=0.33, seed=42)
    dqn_file = str(tmp_path / "dqn_checkpoint.pt")
    dqn_ctrl.save(dqn_file)
    dqn_loaded = DQNController(obs_dim=36, lr=1e-3)
    dqn_loaded.load(dqn_file)
    assert np.isclose(dqn_loaded.epsilon, 0.33)
    assert dqn_loaded.lr == 2e-3
    assert dqn_loaded.obs_dim == 36

    with torch.no_grad():
        t_obs = torch.as_tensor(dummy_obs, dtype=torch.float32).unsqueeze(0)
        q_orig = dqn_ctrl.policy_net(t_obs)
        q_loaded = dqn_loaded.policy_net(t_obs)
        assert torch.allclose(q_orig, q_loaded, atol=1e-6)


# -----------------------------------------------------------------------------
# 3. 100-Step Simulation Integration Tests on SumoIntersectionEnv
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "controller_class,kwargs,signal_mode",
    [
        (FixedTimeController, {"signal_mode": "split", "traffic_regime": "normal"}, "split"),
        (FixedTimeController, {"signal_mode": "symmetric", "traffic_regime": "normal"}, "symmetric"),
        pytest.param(
            MaxPressureController,
            {"min_green": 15.0},
            "split",
            marks=pytest.mark.skip(reason="Pending 5x3/40D migration"),
        ),
        pytest.param(
            QLearningController,
            {"training": True, "seed": 42},
            "split",
            marks=pytest.mark.skip(reason="Pending 5x3/40D migration"),
        ),
        pytest.param(
            DQNController,
            {"training": True, "batch_size": 16, "seed": 42},
            "split",
            marks=pytest.mark.skip(reason="Pending 5x3/40D migration"),
        ),
    ],
)
def test_controller_100_steps_in_sumo_env(controller_class, kwargs, signal_mode):
    """Execute 100 steps for each controller in SumoIntersectionEnv under scenario_normal."""
    env = SumoIntersectionEnv(
        net_file="net/intersection.net.xml",
        route_file="scenarios/scenario_normal.rou.xml",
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
            assert action in [0, 1, 2, 3], f"Invalid action {action} from {controller_class.__name__}"

            next_obs, reward, terminated, truncated, info = env.step(action)
            assert isinstance(next_obs, np.ndarray)
            assert next_obs.shape == (40,)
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
# 4. Phase 2 Bugfix Regression Tests
# -----------------------------------------------------------------------------


def test_max_pressure_rtor_excluded_and_hysteresis():
    """Regression: RTOR lanes excluded from Phase 0 and hysteresis prevents rapid switching."""
    ctrl = MaxPressureController(min_green=15.0, hysteresis=1.0)
    assert "N2J0_0" not in ctrl.PHASE_INCOMING_LANES[0]
    assert "S2J0_0" not in ctrl.PHASE_INCOMING_LANES[0]
    assert len(ctrl.PHASE_INCOMING_LANES[0]) == 6

    ctrl.reset()
    obs = np.zeros(36, dtype=np.float32)
    # Build info where phase 2 has only a tiny advantage (< hysteresis=1.0) over phase 0
    lane_q = {lane: 0.0 for lane in SumoIntersectionEnv.INCOMING_LANES}
    out_q = {lane: 0.0 for lane in SumoIntersectionEnv.OUTGOING_LANES}
    lane_q["E2J0_0"] = 0.5  # phase 2 normalized pressure = 0.5 / 2 = 0.25 (< hysteresis 1.0)
    info = {"step_time": 0.0, "lane_queues_pcu": lane_q, "outflow_lane_pcu": out_q}
    assert ctrl.act(obs, info) == 0
    info["step_time"] = 20.0
    assert ctrl.act(obs, info) == 0


def test_q_learning_starvation_guard_forces_unserved_phase():
    """Regression: QLearningController forces starved phase when time_since_served >= max_red_time."""
    ctrl = QLearningController(training=False, max_red_time=120.0, seed=42)
    ctrl.reset()
    obs = np.zeros(36, dtype=np.float32)
    obs[12] = 0.5  # Non-zero demand on W2J0_0 (phase 3)
    obs[28:32] = [1.0, 0.0, 0.0, 0.0]

    # Set Q-table to strongly prefer phase 0
    ctrl.q_table[:, 0] = 100.0
    ctrl.visit_counts[:, 0] = 10
    ctrl.last_step_time = 120.0
    ctrl.time_since_served = {0: 0.0, 1: 30.0, 2: 30.0, 3: 125.0}

    action = ctrl.act(obs, {"step_time": 125.0, "current_action": 0})
    assert action == 3


def test_dqn_semi_mdp_gamma_eff_and_finite_update(dummy_obs):
    """Regression: DQNController stores Semi-MDP gamma_eff and produces finite loss."""
    ctrl = DQNController(obs_dim=36, gamma=0.95, batch_size=4, replay_start_size=4, seed=42)
    next_obs = np.clip(dummy_obs + 0.05, 0.0, 1.0).astype(np.float32)

    # Stay on phase 0 (dt=5.0) -> gamma_eff = 0.95
    ctrl.update(dummy_obs, 0, -10.0, next_obs, False, {"step_time": 5.0})
    assert np.isclose(ctrl.buffer.buffer[-1][-1], 0.95)

    # Switch to phase 1 (dt=18.0) -> gamma_eff = 0.95 ** (18.0 / 5.0)
    ctrl.update(dummy_obs, 1, -10.0, next_obs, False, {"step_time": 23.0})
    assert np.isclose(ctrl.buffer.buffer[-1][-1], 0.95 ** (18.0 / 5.0))

    ctrl.update(dummy_obs, 0, -10.0, next_obs, False, {"step_time": 28.0})
    res = ctrl.update(dummy_obs, 2, -10.0, next_obs, False, {"step_time": 46.0})
    assert res is not None and np.isfinite(res["loss"])


# -----------------------------------------------------------------------------
# 5. Gate 0 Red-Phase Regression Tests (Root Bug Reproduction)
# -----------------------------------------------------------------------------


def test_max_pressure_total_pcu_and_approaching_vehicles():
    """Red-phase: MaxPressure must weight 6-lane NS_STRAIGHT by total PCU and include moving vehicles."""
    ctrl = MaxPressureController(min_green=15.0, hysteresis=1.0)
    ctrl.reset()

    # 6-lane Phase 0 has 12.0 total PCU (2.0/lane); 2-lane Phase 2 has 6.0 total PCU (3.0/lane).
    # Dividing by len(in_lanes) gave Phase 0 pressure=2.0 < Phase 2 pressure=3.0 (3x bias bug).
    in_pcu = {lane: 0.0 for lane in SumoIntersectionEnv.INCOMING_LANES}
    for lane in ["N2J0_1", "N2J0_2", "N2J0_3", "S2J0_1", "S2J0_2", "S2J0_3"]:
        in_pcu[lane] = 2.0
    for lane in ["E2J0_0", "E2J0_1"]:
        in_pcu[lane] = 3.0
    out_pcu = {lane: 0.0 for lane in SumoIntersectionEnv.OUTGOING_LANES}

    p0 = ctrl.compute_phase_pressure(0, in_pcu, out_pcu, 1.0)
    p2 = ctrl.compute_phase_pressure(2, in_pcu, out_pcu, 1.0)
    assert p0 > p2, f"6-lane NS_STRAIGHT total PCU pressure ({p0}) must exceed 2-lane EAST_ALL ({p2})"

    # Approaching/moving vehicles (lane_effective_pcu > 0 when halting lane_queues_pcu == 0)
    ctrl.reset()
    obs = np.zeros(36, dtype=np.float32)
    obs[28] = 1.0
    zero_q = {lane: 0.0 for lane in SumoIntersectionEnv.INCOMING_LANES}
    eff_pcu = {lane: 0.0 for lane in SumoIntersectionEnv.INCOMING_LANES}
    eff_pcu["E2J0_0"] = 10.0
    eff_pcu["E2J0_1"] = 10.0
    info_moving = {
        "step_time": 0.0,
        "lane_queues_pcu": zero_q,
        "lane_effective_pcu": eff_pcu,
        "outflow_lane_pcu": out_pcu,
    }
    assert ctrl.act(obs, info_moving) == 0
    info_moving["step_time"] = 20.0
    assert ctrl.act(obs, info_moving) == 2, (
        "MaxPressure must switch to EAST_ALL when approaching/moving PCU is high even if halting queue is 0"
    )


def test_dqn_anti_starvation_and_no_switch_collapse(dummy_obs):
    """Red-phase: DQNController must enforce max_red_time and not collapse to 100% switch on zero/single-phase states."""
    ctrl = DQNController(obs_dim=36, max_red_time=120.0, training=False, seed=42)
    ctrl.reset()

    obs_starve = np.zeros(36, dtype=np.float32)
    obs_starve[28] = 1.0  # current phase 0
    obs_starve[12] = 0.5  # demand on W2J0_0 (phase 3)

    # Simulate 125s without serving phase 3
    for t in [0.0, 30.0, 60.0, 90.0]:
        ctrl.act(obs_starve, {"step_time": t, "current_action": 0})
    action = ctrl.act(obs_starve, {"step_time": 125.0, "current_action": 0})
    assert action == 3, f"DQNController must force starved phase 3 after max_red_time=120s, got {action}"

    # Unclipped large negative reward should not saturate gradient at -10.0
    ctrl_train = DQNController(obs_dim=36, batch_size=4, replay_start_size=4, reward_scale=0.01, seed=42)
    next_obs = np.clip(dummy_obs + 0.01, 0.0, 1.0).astype(np.float32)
    ctrl_train.update(dummy_obs, 0, -2500.0, next_obs, False, {"step_dt_s": 5})
    stored_reward = ctrl_train.buffer.buffer[-1][2]
    assert stored_reward < -10.0, f"Reward -2500*0.01=-25.0 should not be hard-clipped to -10.0 (got {stored_reward})"


def test_q_learning_excludes_rtor_and_resolves_6lane_vs_2lane_demand():
    """Red-phase: QLearningController must exclude N2J0_0/S2J0_0 RTOR lanes and normalize per-lane demand."""
    ctrl = QLearningController(training=False, seed=42)
    ctrl.reset()

    # RTOR-only demand on N2J0_0 and S2J0_0 must NOT count toward Phase 0
    obs_rtor = np.zeros(36, dtype=np.float32)
    obs_rtor[28] = 1.0
    obs_rtor[0] = 0.5  # N2J0_0
    obs_rtor[5] = 0.5  # S2J0_0
    info_rtor = {
        "current_action": 0,
        "lane_queues_pcu": {"N2J0_0": 20.0, "S2J0_0": 20.0},
    }
    demands_info = ctrl._get_phase_demands(obs_rtor, info_rtor)
    assert demands_info[0] == 0.0, f"Phase 0 demand must exclude RTOR lanes (info), got {demands_info[0]}"
    demands_obs = ctrl._get_phase_demands(obs_rtor, None)
    assert demands_obs[0] == 0.0, f"Phase 0 demand must exclude RTOR lanes (obs), got {demands_obs[0]}"

    # 6-lane Phase 0 must distinguish medium (2.5 PCU/lane = 15 PCU) vs overloaded (10.0 PCU/lane = 60 PCU)
    obs_p0 = np.zeros(36, dtype=np.float32)
    obs_p0[28] = 1.0
    info_med = {
        "current_action": 0,
        "lane_queues_pcu": {l: 2.5 for l in ["N2J0_1", "N2J0_2", "N2J0_3", "S2J0_1", "S2J0_2", "S2J0_3"]},
    }
    info_over = {
        "current_action": 0,
        "lane_queues_pcu": {l: 10.0 for l in ["N2J0_1", "N2J0_2", "N2J0_3", "S2J0_1", "S2J0_2", "S2J0_3"]},
    }
    s_med = ctrl.discretize_state(obs_p0, info_med)
    s_over = ctrl.discretize_state(obs_p0, info_over)
    assert s_med != s_over, (
        f"6-lane Phase 0 medium (15 PCU) and overloaded (60 PCU) aliased to same state {s_med}"
    )

    # 2-lane Phase 2 must also distinguish medium (3.0 PCU/lane) vs overloaded (12.0 PCU/lane)
    obs_p2 = np.zeros(36, dtype=np.float32)
    obs_p2[30] = 1.0
    s2_med = ctrl.discretize_state(obs_p2, {"current_action": 2, "lane_queues_pcu": {"E2J0_0": 3.0, "E2J0_1": 3.0}})
    s2_over = ctrl.discretize_state(obs_p2, {"current_action": 2, "lane_queues_pcu": {"E2J0_0": 12.0, "E2J0_1": 12.0}})
    assert s2_med != s2_over, (
        f"2-lane Phase 2 medium (6 PCU) and overloaded (24 PCU) aliased to same state {s2_med}"
    )



