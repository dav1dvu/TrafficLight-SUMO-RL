"""Automated unit and integration tests for SumoIntersectionEnv.
Complies with python-pro and architecture-patterns standards.
Designed for qa_engineer review and pytest test suite.
"""

import pytest
import numpy as np
from env.sumo_env import SumoIntersectionEnv


@pytest.fixture(scope="module")
def env_fixture():
    env = SumoIntersectionEnv(
        net_file="net/intersection.net.xml",
        route_file="scenarios/scenario_low.rou.xml",
        add_file="net/mixed_vehicles.add.xml",
        use_gui=False,
        sim_max_time=300,
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        lateral_resolution=0.8,
        seed=42,
    )
    yield env
    env.close()


def test_spaces(env_fixture):
    """Verify Gymnasium space specifications."""
    assert env_fixture.action_space.n == 4
    assert env_fixture.observation_space.shape == (30,)
    assert env_fixture.observation_space.dtype == np.float32


def test_reset(env_fixture):
    """Verify reset functionality and observation invariants."""
    obs, info = env_fixture.reset(seed=42)
    assert isinstance(obs, np.ndarray)
    assert obs.shape == (30,)
    assert np.all(obs >= 0.0) and np.all(obs <= 1.0)
    assert info["step_time"] == 0
    assert info["current_action"] == 0
    assert info["current_phase_name"] == "NS_STRAIGHT"
    assert info["collisions"] == 0
    assert info["teleports"] == 0


def test_step_execution_and_phase_switching(env_fixture):
    """Verify step transitions, safety invariants, and metrics."""
    # Step with same action (should stay green for delta_time=5s)
    obs1, r1, term1, trunc1, info1 = env_fixture.step(0)
    assert info1["step_time"] == 5
    assert info1["current_action"] == 0

    # Step with different action (should execute 3s yellow + 15s green = 18s)
    obs2, r2, term2, trunc2, info2 = env_fixture.step(1)
    assert info2["step_time"] == 5 + 18  # 23s
    assert info2["current_action"] == 1
    assert info2["current_phase_name"] == "NS_LEFT"

    # Step safety assertions
    assert info2["collisions"] == 0
    assert info2["teleports"] == 0
    assert isinstance(r2, float)
    assert r2 <= 0.0  # Reward is negative queue/waiting penalty


def test_scenario_switching(env_fixture):
    """Verify dynamically loading different scenario route files."""
    obs_peak, info_peak = env_fixture.reset(options={"scenario": "peak"})
    assert env_fixture.is_running
    obs_next, r, term, trunc, info_next = env_fixture.step(2)
    assert info_next["current_action"] == 2
    assert info_next["collisions"] == 0
