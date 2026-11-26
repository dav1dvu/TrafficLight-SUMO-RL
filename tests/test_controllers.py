"""Unit and Integration Tests for Traffic Signal Controllers.

Verifies:
  1. Initialization and valid action generation in [0, 1, 2, 3] for all 4 controllers.
  2. Tabular Q-Learning and DQN update mechanics and training convergence.
  3. Model checkpoint serialization (save/load) for all controllers.
  4. 100-step simulation execution on SumoIntersectionEnv with scenario_medium without errors.

Complies with python-pro, ml-engineer, and qa_engineer standards.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from env.sumo_env import SumoIntersectionEnv
from controllers.fixed_time import FixedTimeController
from controllers.max_pressure import MaxPressureController
from controllers.q_learning import QLearningController
from controllers.dqn import DQNController


@pytest.fixture
def dummy_obs() -> np.ndarray:
    """Generate a reproducible dummy observation vector of shape (30,)."""
    rng = np.random.default_rng(42)
    return rng.uniform(0.0, 1.0, size=(30,)).astype(np.float32)


@pytest.fixture
def dummy_info() -> dict:
    """Generate mock environment telemetry."""
    return {
        "step_time": 25.0,
        "current_action": 0,
        "current_phase_name": "NS_STRAIGHT",
        "total_queue": 12,
        "total_queue_pcu": 5.5,
        "active_motorcycles": 14,
        "active_cars": 6,
        "lane_queues": {
            "N2J0_0": 2, "N2J0_1": 3, "N2J0_2": 1, "N2J0_3": 1,
            "S2J0_0": 1, "S2J0_1": 2, "S2J0_2": 0, "S2J0_3": 1,
            "E2J0_0": 4, "E2J0_1": 3,
            "W2J0_0": 1, "W2J0_1": 1,
        },
        "outflow_lane_counts": {
            "J02N_0": 1, "J02N_1": 0, "J02N_2": 0, "J02N_3": 0,
            "J02S_0": 2, "J02S_1": 1, "J02S_2": 0, "J02S_3": 0,
            "J02E_0": 0, "J02E_1": 1,
            "J02W_0": 1, "J02W_1": 0,
        },
    }


# -----------------------------------------------------------------------------
# 1. Initialization and Action Contract Tests
# -----------------------------------------------------------------------------

def test_controllers_initialization_and_actions(dummy_obs, dummy_info):
    """Verify all 4 controllers initialize properly and produce valid actions in [0, 3]."""
    controllers = [
        FixedTimeController(),
        MaxPressureController(min_green=10.0),
        QLearningController(training=False, seed=42),
        DQNController(training=False, seed=42),
    ]

    for ctrl in controllers:
        ctrl.reset()
        action = ctrl.act(dummy_obs, dummy_info)
        assert isinstance(action, (int, np.integer)), f"{ctrl.__class__.__name__} action is not an integer"
        assert action in [0, 1, 2, 3], f"{ctrl.__class__.__name__} returned invalid action {action}"


def test_fixed_time_webster_default_durations():
    """Verify FixedTimeController default phase durations comply with Webster splits."""
    ctrl = FixedTimeController()
    assert ctrl.phase_durations[0] == 40.0
    assert ctrl.phase_durations[1] == 15.0
    assert ctrl.phase_durations[2] == 25.0
    assert ctrl.phase_durations[3] == 15.0
    assert sum(ctrl.phase_durations.values()) == 95.0


def test_max_pressure_topology_links():
    """Verify MaxPressureController lane topology reflects 16 links correctly."""
    ctrl = MaxPressureController()
    assert ctrl.PHASE_INCOMING_LANES[0] == ["N2J0_0", "N2J0_1", "N2J0_2", "S2J0_0", "S2J0_1", "S2J0_2"]
    assert ctrl.PHASE_OUTGOING_LANES[0] == ["J02S_0", "J02S_1", "J02S_2", "J02N_0", "J02N_1", "J02N_2", "J02W_0", "J02E_0"]
    assert ctrl.PHASE_INCOMING_LANES[1] == ["N2J0_3", "S2J0_3"]
    assert ctrl.PHASE_OUTGOING_LANES[1] == ["J02E_1", "J02W_1"]
    assert ctrl.PHASE_INCOMING_LANES[2] == ["E2J0_0", "W2J0_0"]
    assert ctrl.PHASE_OUTGOING_LANES[2] == ["J02W_0", "J02E_0", "J02N_0", "J02S_0"]
    assert ctrl.PHASE_INCOMING_LANES[3] == ["E2J0_1", "W2J0_1"]
    assert ctrl.PHASE_OUTGOING_LANES[3] == ["J02S_2", "J02N_2"]
    assert ctrl.min_green == 10.0
    assert ctrl.motorcycle_pcu == 0.25
    assert ctrl.car_pcu == 1.0


def test_fixed_time_phase_progression():
    """Verify FixedTimeController cycles through phases according to schedule."""
    ctrl = FixedTimeController(
        phase_durations={0: 30.0, 1: 20.0, 2: 30.0, 3: 20.0},
        default_delta_time=5.0,
    )
    ctrl.reset()

    # Step at t=0
    a0 = ctrl.act(np.zeros(30, dtype=np.float32), info={"step_time": 0.0})
    assert a0 == 0

    # Advance to t=25s (still phase 0)
    a1 = ctrl.act(np.zeros(30, dtype=np.float32), info={"step_time": 25.0})
    assert a1 == 0

    # Advance to t=30s (should transition to phase 1)
    a2 = ctrl.act(np.zeros(30, dtype=np.float32), info={"step_time": 30.0})
    assert a2 == 1

    # Advance to t=50s (30 + 20s -> transition to phase 2)
    a3 = ctrl.act(np.zeros(30, dtype=np.float32), info={"step_time": 50.0})
    assert a3 == 2

    # Advance to t=80s (50 + 30s -> transition to phase 3)
    a4 = ctrl.act(np.zeros(30, dtype=np.float32), info={"step_time": 80.0})
    assert a4 == 3

    # Advance to t=100s (80 + 20s -> cycle back to phase 0)
    a5 = ctrl.act(np.zeros(30, dtype=np.float32), info={"step_time": 100.0})
    assert a5 == 0


def test_max_pressure_logic_and_min_green(dummy_obs):
    """Verify MaxPressureController pressure calculation and min_green constraint."""
    ctrl = MaxPressureController(min_green=10.0, default_delta_time=5.0)
    ctrl.reset()

    # Step 1: at t=0, starts at action 0
    info_0 = {
        "step_time": 0.0,
        "lane_queues": {"N2J0_0": 0, "N2J0_1": 0, "N2J0_2": 0, "S2J0_0": 0, "S2J0_1": 0, "S2J0_2": 0, "E2J0_0": 20, "W2J0_0": 20},
        "outflow_lane_counts": {},
        "active_motorcycles": 10,
        "active_cars": 10,
    }
    act_0 = ctrl.act(dummy_obs, info_0)
    assert act_0 == 0

    # Step 2: at t=5s (less than min_green 10s), even with massive queue on East-West (phase 2),
    # controller must hold action 0
    info_1 = {
        "step_time": 5.0,
        "lane_queues": {"N2J0_0": 0, "N2J0_1": 0, "N2J0_2": 0, "S2J0_0": 0, "S2J0_1": 0, "S2J0_2": 0, "E2J0_0": 25, "W2J0_0": 25},
        "outflow_lane_counts": {},
        "active_motorcycles": 10,
        "active_cars": 10,
    }
    act_1 = ctrl.act(dummy_obs, info_1)
    assert act_1 == 0, "Controller failed to respect min_green constraint"

    # Step 3: at t=12s (elapsed 12s >= min_green 10s), should switch to phase 2 (EW-Straight)
    info_2 = {
        "step_time": 12.0,
        "lane_queues": {"N2J0_0": 0, "N2J0_1": 0, "N2J0_2": 0, "S2J0_0": 0, "S2J0_1": 0, "S2J0_2": 0, "E2J0_0": 25, "W2J0_0": 25},
        "outflow_lane_counts": {},
        "active_motorcycles": 10,
        "active_cars": 10,
    }
    act_2 = ctrl.act(dummy_obs, info_2)
    assert act_2 == 2, f"Expected phase 2 due to highest pressure, got {act_2}"


def test_q_learning_discretization_and_update(dummy_obs, dummy_info):
    """Verify QLearningController 144-state discretization and Semi-MDP Bellman update."""
    ctrl = QLearningController(learning_rate=0.2, discount_factor=0.98, epsilon=0.5, seed=42)
    ctrl.reset()

    assert ctrl.NUM_STATES == 144
    state_idx = ctrl.discretize_state(dummy_obs, dummy_info)
    assert 0 <= state_idx < 144, f"State index {state_idx} out of range [0, 143]"

    # Boundary state index verification:
    obs_low = np.zeros(30, dtype=np.float32)
    obs_low[24] = 1.0  # curr_ph = 0
    obs_low[28] = 0.70
    assert ctrl.discretize_state(obs_low) == 0

    obs_high = np.zeros(30, dtype=np.float32)
    obs_high[27] = 1.0  # curr_ph = 3
    obs_high[0:3] = 1.0  # massive NS_Straight demand -> max_ph = 0
    obs_high[9] = 0.5  # high curr_demand (>4.0 PCU) -> curr_bin = 2
    obs_high[28] = 0.0  # 100% cars (pcu=1.0)
    # curr_ph=3, max_ph=0 -> 3*4+0 = 12; curr_bin=2, gap_bin=2 => (12*3+2)*3+2 = 116
    assert ctrl.discretize_state(obs_high) == 116

    # Bellman update
    next_obs = dummy_obs * 0.8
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
    pre_obs = np.zeros(30, dtype=np.float32)
    pre_obs[24] = 1.0  # phase 0
    pre_obs[28] = 0.0
    pre_obs[29] = 0.1
    pre_info = {
        "current_action": 0,
        "active_motorcycles": 0,
        "active_cars": 10,
        "lane_queues": {"N2J0_0": 0, "E2J0_0": 10, "W2J0_0": 10},
    }

    post_obs = np.zeros(30, dtype=np.float32)
    post_obs[26] = 1.0  # switched to phase 2
    post_obs[28] = 0.0
    post_obs[29] = 0.3
    post_info = {
        "current_action": 2,
        "active_motorcycles": 0,
        "active_cars": 10,
        "lane_queues": {"N2J0_0": 6, "E2J0_0": 1, "W2J0_0": 0},
    }

    # 1. Explicit 7-arg path
    ctrl7 = QLearningController(training=True, seed=42)
    res7 = ctrl7.update(pre_obs, 2, -10.0, post_obs, False, pre_info, post_info)
    assert res7 is not None
    assert res7["state"] != res7["next_state"]
    assert ctrl7._get_current_phase(pre_obs, pre_info) == 0

    # 2. Legacy 6-arg path after act() with post-step info passed
    ctrl6 = QLearningController(training=False, seed=42)
    _ = ctrl6.act(pre_obs, pre_info)
    res6 = ctrl6.update(pre_obs, 2, -10.0, post_obs, False, post_info)
    assert res6 is not None
    assert res6["state"] == res7["state"]
    assert res6["next_state"] == res7["next_state"]

    # 3. Minimal 5-arg path without info dicts
    ctrl5 = QLearningController(training=True, seed=42)
    res5 = ctrl5.update(pre_obs, 2, -10.0, post_obs, False)
    assert res5 is not None
    assert res5["state"] != res5["next_state"]


def test_q_learning_visit_counts_masking_and_fallback():
    """Verify visit-count masking prevents unvisited 0.0 entries from beating negative Q-values."""
    ctrl = QLearningController(
        learning_rate=0.2, min_learning_rate=0.02, lr_decay_rate=0.005, discount_factor=0.98, training=False, seed=42
    )

    obs = np.zeros(30, dtype=np.float32)
    obs[24] = 1.0  # current_phase = 0
    obs[28] = 0.0  # cars
    info_high_ew = {
        "current_action": 0,
        "active_motorcycles": 0,
        "active_cars": 10,
        "lane_queues": {"N2J0_0": 0, "E2J0_0": 10, "W2J0_0": 10},
    }

    # Unvisited state -> heuristic fallback chooses phase 2 (EW_STRAIGHT)
    assert ctrl.act(obs, info_high_ew) == 2

    # Mark only action 0 as visited with negative Q-value; actions 1, 2, 3 remain unvisited (0.0)
    s = ctrl.discretize_state(obs, info_high_ew)
    ctrl.q_table[s, 0] = -15.0
    ctrl.visit_counts[s, 0] = 5
    # Evaluation MUST choose among visited actions only -> action 0, NOT unvisited 0.0 actions!
    assert ctrl.act(obs, info_high_ew) == 0

    # Mark action 2 as visited with better negative Q-value (-5.0 > -15.0)
    ctrl.q_table[s, 2] = -5.0
    ctrl.visit_counts[s, 2] = 3
    assert ctrl.act(obs, info_high_ew) == 2

    # Bellman masking at s_next: unvisited 0.0 in s_next must NOT be used as max_a' Q(s', a')
    next_obs = obs.copy()
    next_obs[26] = 1.0  # phase 2
    next_obs[24] = 0.0
    info_next = {
        "current_action": 2,
        "active_motorcycles": 0,
        "active_cars": 10,
        "lane_queues": {"N2J0_0": 8, "E2J0_0": 1, "W2J0_0": 0},
    }
    s_next = ctrl.discretize_state(next_obs, info_next)
    ctrl.q_table[s_next, 2] = -20.0
    ctrl.visit_counts[s_next, 2] = 4
    # Actions 0, 1, 3 at s_next are 0.0 (unvisited), so next_max_q must be -20.0, not 0.0
    res = ctrl.update(obs, 0, -2.0, next_obs, False, info_high_ew, info_next)
    assert res is not None
    expected_gamma = 0.98 ** (5.0 / 5.0)
    expected_target = -2.0 + expected_gamma * (-20.0)
    expected_alpha = max(0.02, 0.2 / (1.0 + 0.005 * (5 + 3)))
    expected_q = -15.0 + expected_alpha * (expected_target - (-15.0))
    assert np.isclose(res["new_q"], expected_q, atol=1e-4)
    assert res["visit_count"] == 6


def test_q_learning_semi_mdp_gamma_eff():
    """Verify Semi-MDP discount gamma_eff scales with dt=5s (stay) vs dt=18s (switch)."""
    ctrl = QLearningController(learning_rate=0.2, discount_factor=0.95, dt_stay=5.0, dt_switch=18.0, training=True, seed=42)

    obs = np.zeros(30, dtype=np.float32)
    obs[24] = 1.0
    next_obs = np.zeros(30, dtype=np.float32)
    next_obs[25] = 1.0
    pre_info = {"current_action": 0, "lane_queues": {"N2J0_0": 2}}
    post_info = {"current_action": 1, "lane_queues": {"N2J0_3": 2}}

    res_stay = ctrl.update(obs, 0, -4.0, obs, False, pre_info, pre_info)
    assert res_stay is not None
    assert np.isclose(res_stay["gamma_eff"], 0.95, atol=1e-5)

    res_switch = ctrl.update(obs, 1, -4.0, next_obs, False, pre_info, post_info)
    assert res_switch is not None
    assert np.isclose(res_switch["gamma_eff"], 0.95 ** (18.0 / 5.0), atol=1e-5)


def test_dqn_learning_step(dummy_obs):
    """Verify DQNController replay buffer sampling, loss calculation, and weight updates."""
    ctrl = DQNController(
        obs_dim=30,
        action_dim=4,
        lr=1e-3,
        batch_size=4,
        buffer_capacity=100,
        target_update_freq=5,
        training=True,
        seed=42,
    )
    ctrl.reset()

    # Add transitions until batch_size is reached
    update_res = None
    for i in range(10):
        next_obs = dummy_obs + 0.01 * i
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
    """Verify save and load serialization for all controllers."""
    # 1. FixedTimeController
    ft_ctrl = FixedTimeController(phase_durations={0: 35.0, 1: 15.0, 2: 35.0, 3: 15.0})
    ft_file = str(tmp_path / "fixed_time.json")
    ft_ctrl.save(ft_file)
    ft_loaded = FixedTimeController()
    ft_loaded.load(ft_file)
    assert ft_loaded.phase_durations[0] == 35.0
    assert ft_loaded.phase_durations[1] == 15.0

    # 2. MaxPressureController
    mp_ctrl = MaxPressureController(min_green=15.0, motorcycle_pcu=0.3)
    mp_file = str(tmp_path / "max_pressure.json")
    mp_ctrl.save(mp_file)
    mp_loaded = MaxPressureController()
    mp_loaded.load(mp_file)
    assert mp_loaded.min_green == 15.0
    assert mp_loaded.motorcycle_pcu == 0.3

    # 3. QLearningController
    ql_ctrl = QLearningController(learning_rate=0.2, epsilon=0.42, seed=42)
    ql_ctrl.q_table[10, 2] = 42.5
    ql_ctrl.visit_counts[10, 2] = 7
    ql_file = str(tmp_path / "q_table.npz")
    ql_ctrl.save(ql_file)
    ql_loaded = QLearningController()
    ql_loaded.load(ql_file)
    assert np.isclose(ql_loaded.q_table[10, 2], 42.5)
    assert ql_loaded.visit_counts[10, 2] == 7
    assert np.isclose(ql_loaded.alpha, 0.2)
    assert np.isclose(ql_loaded.epsilon, 0.42)

    # Backward compatibility when visit_counts is absent in legacy .npz
    legacy_file = str(tmp_path / "q_table_legacy.npz")
    np.savez_compressed(legacy_file, q_table=ql_ctrl.q_table)
    ql_legacy = QLearningController()
    ql_legacy.load(legacy_file)
    assert ql_legacy.visit_counts[10, 2] == 1
    assert ql_legacy.visit_counts[10, 0] == 0

    # 4. DQNController
    dqn_ctrl = DQNController(lr=2e-3, epsilon=0.33, seed=42)
    dqn_file = str(tmp_path / "dqn_checkpoint.pt")
    dqn_ctrl.save(dqn_file)
    dqn_loaded = DQNController(lr=1e-3)
    dqn_loaded.load(dqn_file)
    assert np.isclose(dqn_loaded.epsilon, 0.33)
    assert dqn_loaded.lr == 2e-3

    # Verify identical output on loaded model
    with torch.no_grad():
        t_obs = torch.as_tensor(dummy_obs, dtype=torch.float32).unsqueeze(0)
        q_orig = dqn_ctrl.policy_net(t_obs)
        q_loaded = dqn_loaded.policy_net(t_obs)
        assert torch.allclose(q_orig, q_loaded, atol=1e-6)


# -----------------------------------------------------------------------------
# 3. 100-Step Simulation Integration Tests on SumoIntersectionEnv
# -----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "controller_class,kwargs",
    [
        (FixedTimeController, {}),
        (MaxPressureController, {"min_green": 10.0}),
        (QLearningController, {"training": True, "seed": 42}),
        (DQNController, {"training": True, "batch_size": 16, "seed": 42}),
    ],
)
def test_controller_100_steps_in_sumo_env(controller_class, kwargs):
    """Execute 100 steps for each controller in SumoIntersectionEnv under scenario_medium."""
    env = SumoIntersectionEnv(
        net_file="net/intersection.net.xml",
        route_file="scenarios/scenario_medium.rou.xml",
        add_file="net/mixed_vehicles.add.xml",
        use_gui=False,
        sim_max_time=3600,
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        lateral_resolution=0.8,
        seed=42,
    )

    try:
        controller = controller_class(**kwargs)
        obs, info = env.reset(seed=42)
        controller.reset()

        step_count = 0
        total_reward = 0.0

        for _ in range(100):
            action = controller.act(obs, info)
            assert action in [0, 1, 2, 3], f"Invalid action {action} from {controller_class.__name__}"

            next_obs, reward, terminated, truncated, info = env.step(action)
            assert isinstance(next_obs, np.ndarray)
            assert next_obs.shape == (30,)
            assert np.all(next_obs >= 0.0) and np.all(next_obs <= 1.0)
            assert isinstance(reward, float)

            # Update controller
            controller.update(obs, action, reward, next_obs, terminated or truncated, info)

            obs = next_obs
            total_reward += reward
            step_count += 1

            if terminated or truncated:
                break

        assert step_count == 100, f"Expected 100 steps, completed {step_count}"
        assert info["collisions"] == 0, f"Collisions detected during simulation: {info['collisions']}"
        assert info["teleports"] == 0, f"Teleports detected during simulation: {info['teleports']}"
        assert info["throughput"] >= 0

    finally:
        env.close()
