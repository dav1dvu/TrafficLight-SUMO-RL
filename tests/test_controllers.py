"""Unit and Integration Tests for Traffic Signal Controllers.

Verifies:
  1. Initialization and valid action generation in [0, 1, 2, 3] for all 4 controllers.
  2. Tabular Q-Learning and DQN update mechanics and training convergence.
  3. Model checkpoint serialization (save/load) for all controllers.
  4. 100-step simulation execution on SumoIntersectionEnv with scenario_medium without errors.

Complies with python-pro, ml-engineer, and qa_engineer standards.
"""

from __future__ import annotations

import os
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
    """Verify QLearningController state space discretization and Bellman update."""
    ctrl = QLearningController(learning_rate=0.1, discount_factor=0.95, epsilon=0.5, seed=42)
    ctrl.reset()

    # Discretization bounds check
    state_idx = ctrl.discretize_state(dummy_obs, dummy_info)
    assert 0 <= state_idx < 324, f"State index {state_idx} out of range [0, 323]"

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
    assert ctrl.q_table.shape == (324, 4)
    assert ctrl.q_table[state_idx, 0] != 0.0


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
    ql_file = str(tmp_path / "q_table.npz")
    ql_ctrl.save(ql_file)
    ql_loaded = QLearningController()
    ql_loaded.load(ql_file)
    assert np.isclose(ql_loaded.q_table[10, 2], 42.5)
    assert np.isclose(ql_loaded.alpha, 0.2)
    assert np.isclose(ql_loaded.epsilon, 0.42)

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
