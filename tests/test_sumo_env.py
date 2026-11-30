"""Automated unit and integration tests for SumoIntersectionEnv (5x2 RTOR, 36D obs)."""

from __future__ import annotations

import numpy as np
import pytest

from env.sumo_env import SumoIntersectionEnv


@pytest.fixture(scope="module")
def env_fixture():
    env = SumoIntersectionEnv(
        net_file="net/intersection.net.xml",
        route_file="scenarios/scenario_normal.rou.xml",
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
    """Verify Gymnasium space specifications and 5x2 lane/timing constants."""
    assert env_fixture.action_space.n == 4
    assert env_fixture.observation_space.shape == (36,)
    assert env_fixture.observation_space.dtype == np.float32
    assert len(env_fixture.INCOMING_LANES) == 14
    assert len(env_fixture.OUTGOING_LANES) == 14
    assert env_fixture.min_green_time == 15
    assert env_fixture.yellow_time == 3
    assert env_fixture.delta_time == 5


def test_reset(env_fixture):
    """Verify reset functionality, 36D observation invariants, and 3-class telemetry."""
    obs, info = env_fixture.reset(seed=42)
    assert isinstance(obs, np.ndarray)
    assert obs.shape == (36,)
    assert np.all(obs >= 0.0) and np.all(obs <= 1.0)
    assert np.allclose(obs[28:32], [1.0, 0.0, 0.0, 0.0])
    assert np.isclose(np.sum(obs[32:35]), 1.0, atol=1e-5)
    assert info["step_time"] == 0
    assert info["current_action"] == 0
    assert info["current_phase_name"] == "NS_STRAIGHT"
    assert info["collisions"] == 0
    assert info["teleports"] == 0
    for key in (
        "total_queue_m",
        "active_buses",
        "lane_queues_pcu",
        "outflow_lane_pcu",
        "co2_bus_mg",
        "fuel_bus_ml",
    ):
        assert key in info, f"Missing expected info key: {key}"


def test_step_execution_and_phase_switching(env_fixture):
    """Verify step transitions, Split-Phasing names, min_green=15s, and vehicle records."""
    # Step with same action (stays green for delta_time=5s)
    obs1, _r1, _term1, _trunc1, info1 = env_fixture.step(0)
    assert obs1.shape == (36,)
    assert info1["step_time"] == 5
    assert info1["current_action"] == 0

    # Step with different action (executes 3s yellow + 15s min_green = 18s)
    obs2, r2, _term2, _trunc2, info2 = env_fixture.step(1)
    assert obs2.shape == (36,)
    assert info2["step_time"] == 5 + 18  # 23s
    assert info2["current_action"] == 1
    assert info2["current_phase_name"] == "NS_LEFT"
    assert info2["collisions"] == 0
    assert info2["teleports"] == 0
    assert isinstance(r2, float)
    assert r2 <= 0.0

    # Switch to Split-Phasing EAST_ALL and WEST_ALL
    _, _, _, _, info3 = env_fixture.step(2)
    assert info3["step_time"] == 23 + 18
    assert info3["current_phase_name"] == "EAST_ALL"

    _, _, _, _, info4 = env_fixture.step(3)
    assert info4["step_time"] == 41 + 18
    assert info4["current_phase_name"] == "WEST_ALL"

    # Verify micro-step vehicle records track time_loss and accum_wait
    records = env_fixture.get_vehicle_records()
    assert len(records) > 0
    sample_rec = next(iter(records.values()))
    assert "time_loss" in sample_rec
    assert "accum_wait" in sample_rec
    assert sample_rec["time_loss"] >= 0.0


@pytest.mark.parametrize("scenario", ["peak", "asym", "dynamic_wave"])
def test_scenario_switching(env_fixture, scenario: str):
    """Verify dynamically loading all new 5x2 scenario route files."""
    obs_sc, _info_sc = env_fixture.reset(options={"scenario": scenario})
    assert env_fixture.is_running
    assert obs_sc.shape == (36,)
    obs_next, _, _, _, info_next = env_fixture.step(2)
    assert obs_next.shape == (36,)
    assert info_next["current_action"] == 2
    assert info_next["current_phase_name"] == "EAST_ALL"
    assert info_next["collisions"] == 0
    assert info_next["teleports"] == 0
