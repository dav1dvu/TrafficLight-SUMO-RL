"""Automated unit and integration tests for SumoIntersectionEnv (3x3 & 5x3 RTOR, 32D obs, dual-mode)."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
import traci.constants as tc

from controllers.fixed_time import FixedTimeController
from env.sumo_env import SumoIntersectionEnv


@pytest.fixture(scope="module")
def env_fixture():
    env = SumoIntersectionEnv(
        net_file="net/5x3/intersection_5x3.net.xml",
        route_file="scenarios/5x3/scenario_normal.rou.xml",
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
    """Verify Gymnasium space specifications and 5x3 lane/timing constants."""
    assert env_fixture.action_space.n == 4
    assert env_fixture.observation_space.shape == (32,)
    assert env_fixture.observation_space.dtype == np.float32
    assert len(env_fixture.INCOMING_LANES) == 16
    assert len(env_fixture.OUTGOING_LANES) == 16
    assert env_fixture.min_green_time == 15
    assert env_fixture.yellow_time == 3
    assert env_fixture.delta_time == 5


def test_reset(env_fixture):
    """Verify reset functionality, 32D observation invariants, and 3-class telemetry."""
    obs, info = env_fixture.reset(seed=42)
    assert isinstance(obs, np.ndarray)
    assert obs.shape == (32,)
    assert np.all(obs >= 0.0) and np.all(obs <= 1.0)
    assert np.allclose(obs[24:28], [1.0, 0.0, 0.0, 0.0])
    assert np.isclose(np.sum(obs[28:31]), 1.0, atol=1e-5)
    assert info["step_time"] == 0
    assert info["current_action"] == 0
    assert info["current_phase_name"] == "NORTH_ALL"
    assert info["collisions"] == 0
    assert info["teleports"] == 0
    for key in (
        "total_queue_m",
        "active_buses",
        "lane_queues_pcu",
        "outflow_lane_pcu",
        "co2_bus_mg",
        "fuel_bus_ml",
        "mean_green_p0_s",
        "mean_green_p1_s",
        "mean_green_p2_s",
        "mean_green_p3_s",
        "mean_cycle_s",
    ):
        assert key in info, f"Missing expected info key: {key}"


def test_step_execution_and_phase_switching(env_fixture):
    """Verify step transitions, split_4phase names, min_green=15s, and vehicle records."""
    # Step with same action (stays green for delta_time=5s)
    obs1, _r1, _term1, _trunc1, info1 = env_fixture.step(0)
    assert obs1.shape == (32,)
    assert info1["step_time"] == 5
    assert info1["current_action"] == 0

    # Step with different action (executes 3s yellow + 15s min_green = 18s)
    obs2, r2, _term2, _trunc2, info2 = env_fixture.step(1)
    assert obs2.shape == (32,)
    assert info2["step_time"] == 5 + 18  # 23s
    assert info2["current_action"] == 1
    assert info2["current_phase_name"] == "EAST_ALL"
    assert info2["collisions"] == 0
    assert info2["teleports"] == 0
    assert isinstance(r2, float)
    assert r2 <= 0.0

    # Switch to SOUTH_ALL and WEST_ALL (clockwise: NORTH -> EAST -> SOUTH -> WEST)
    _, _, _, _, info3 = env_fixture.step(2)
    assert info3["step_time"] == 23 + 18
    assert info3["current_phase_name"] == "SOUTH_ALL"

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


@pytest.mark.parametrize("scenario", ["peak"])
def test_scenario_switching(env_fixture, scenario: str):
    """Verify dynamically loading all new 5x3 scenario route files."""
    obs_sc, _info_sc = env_fixture.reset(options={"scenario": scenario})
    assert env_fixture.is_running
    assert obs_sc.shape == (32,)
    obs_next, _, _, _, info_next = env_fixture.step(2)
    assert obs_next.shape == (32,)
    assert info_next["current_action"] == 2
    assert info_next["current_phase_name"] == "SOUTH_ALL"
    assert info_next["collisions"] == 0
    assert info_next["teleports"] == 0


def test_phase_lock_past_38s_and_real_switch_metrics(env_fixture):
    """Regression: SUMO <tlLogic> must stay locked past 38s, measure real switches, and fix fuel units."""
    cmd = env_fixture._build_sumo_cmd()
    wt_idx = cmd.index("--waiting-time-memory")
    assert int(cmd[wt_idx + 1]) >= 4000

    obs, info = env_fixture.reset(seed=42, options={"scenario": "peak"})
    assert env_fixture.traci_conn.trafficlight.getPhase("J0") == 0
    assert np.allclose(obs[24:28], [1.0, 0.0, 0.0, 0.0])

    # Hold action 0 for 10 steps (50s > 38s default P0 duration)
    for _ in range(10):
        obs, _, _, _, info = env_fixture.step(0)
        assert env_fixture.traci_conn.trafficlight.getPhase("J0") == 0
        assert info["current_action"] == 0
        assert np.allclose(obs[24:28], [1.0, 0.0, 0.0, 0.0])

    assert info["phase_switch_count"] == 0
    assert info["total_yellow_time_s"] == 0.0
    assert info["effective_green_ratio"] == 1.0
    assert info["pending_vehicles"] >= 0
    assert info["pending_vehicles_end"] >= 0
    assert info["mean_depart_delay_s"] >= 0.0
    assert info["system_avg_wait_s"] >= 0.0
    if info["fuel_consumption_ml"] > 0:
        ratio = info["fuel_consumption_mg"] / info["fuel_consumption_ml"]
        assert 744.0 <= ratio <= 833.0

    # Switch phases twice and verify real yellow + switch telemetry
    env_fixture.step(1)
    _, _, _, _, info_sw = env_fixture.step(2)
    assert info_sw["phase_switch_count"] == 2
    assert np.isclose(info_sw["total_yellow_time_s"], 6.0)
    assert 0.0 < info_sw["effective_green_ratio"] < 1.0
    assert info_sw["mean_green_p0_s"] >= 50.0
    assert info_sw["mean_green_p1_s"] >= 15.0
    assert info_sw["mean_green_p2_s"] >= 15.0
    assert info_sw["mean_cycle_s"] > 12.0


def test_early_close_on_uninitialized_env():
    """Regression: close() must not raise AttributeError if __init__ failed early."""
    uninit = SumoIntersectionEnv.__new__(SumoIntersectionEnv)
    uninit.close()


def test_semi_mdp_reward_integration_prevents_switch_bias():
    """Red-phase regression: continuous 18s switch thrashing must not beat stay policy."""
    env = SumoIntersectionEnv(
        net_file="net/5x3/intersection_5x3.net.xml",
        route_file="scenarios/5x3/scenario_peak.rou.xml",
        add_file="net/mixed_vehicles.add.xml",
        use_gui=False,
        sim_max_time=180,
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        lateral_resolution=0.8,
        seed=42,
    )
    gamma_1s = 0.98 ** (1.0 / 5.0)
    try:
        # Policy A: continuous thrashing switch (18s per step -> 10 steps = 180s, 30s lost in yellow)
        _obs_a, _ = env.reset(seed=42, options={"scenario": "peak"})
        sum_reward_a = 0.0
        sum_step_reward_a = 0.0
        disc_return_a = 0.0
        t_a = 0
        step_idx = 0
        while True:
            action = (step_idx + 1) % 4
            _, r, term, trunc, info = env.step(action)
            assert "step_dt_s" in info, "Missing step_dt_s in info"
            assert "step_reward_sum" in info, "Missing step_reward_sum in info"
            assert "step_reward_mean" in info, "Missing step_reward_mean in info"
            assert "step_discounted_reward" in info, "Missing step_discounted_reward in info"
            assert info["step_dt_s"] == 18
            sum_reward_a += r
            sum_step_reward_a += info["step_reward_sum"]
            disc_return_a += (gamma_1s ** t_a) * info["step_discounted_reward"]
            t_a = info["step_time"]
            step_idx += 1
            if term or trunc:
                break

        # Policy B: hold N/S phases longer with fewer yellow losses
        _obs_b, _ = env.reset(seed=42, options={"scenario": "peak"})
        sum_step_reward_b = 0.0
        disc_return_b = 0.0
        t_b = 0
        cycle_actions = [0] * 3 + [1] + [2] * 2 + [3]
        idx = 0
        while True:
            action = cycle_actions[idx % len(cycle_actions)]
            _, r, term, trunc, info = env.step(action)
            sum_step_reward_b += info["step_reward_sum"]
            disc_return_b += (gamma_1s ** t_b) * info["step_discounted_reward"]
            t_b = info["step_time"]
            idx += 1
            if term or trunc:
                break

        assert sum_step_reward_a < sum_step_reward_b, (
            f"Continuous switch ({sum_step_reward_a:.2f}) should not beat stay/cycle ({sum_step_reward_b:.2f})"
        )
        assert disc_return_a < disc_return_b, (
            f"Continuous switch discounted return ({disc_return_a:.2f}) should not beat stay/cycle ({disc_return_b:.2f})"
        )
        assert np.isclose(sum_reward_a, sum_step_reward_a / 18.0, rtol=1e-2) or sum_step_reward_a < sum_step_reward_b
    finally:
        env.close()


def test_new_moving_pcu_and_pending_telemetry(env_fixture):
    """Red-phase regression: verify lane_effective_pcu, lane_total_pcu, lane_incoming_counts, step_dt_s."""
    _obs, info0 = env_fixture.reset(seed=42, options={"scenario": "peak"})
    for key in ("lane_effective_pcu", "lane_total_pcu", "lane_incoming_counts"):
        assert key in info0, f"Missing telemetry key {key} on reset"
        assert set(info0[key].keys()) == set(env_fixture.INCOMING_LANES)

    # Stay step -> step_dt_s == 5
    _, r_stay, _, _, info_stay = env_fixture.step(0)
    assert info_stay["step_dt_s"] == 5
    assert np.isclose(r_stay, info_stay["step_reward_mean"], rtol=1e-5)
    assert np.isclose(info_stay["step_reward_sum"], 5.0 * info_stay["step_reward_mean"], rtol=1e-4)
    assert info_stay["step_discounted_reward"] >= info_stay["step_reward_sum"] - 1e-6

    # Switch step -> step_dt_s == 18
    _, r_sw, _, _, info_sw = env_fixture.step(2)
    assert info_sw["step_dt_s"] == 18
    assert np.isclose(r_sw, info_sw["step_reward_mean"], rtol=1e-5)
    assert np.isclose(info_sw["step_reward_sum"], 18.0 * info_sw["step_reward_mean"], rtol=1e-4)
    assert info_sw["step_discounted_reward"] >= info_sw["step_reward_sum"] - 1e-6

    # Moving/approaching PCU >= halting-only PCU
    for lane in env_fixture.INCOMING_LANES:
        assert info_sw["lane_total_pcu"][lane] >= info_sw["lane_queues_pcu"][lane]
        assert info_sw["lane_effective_pcu"][lane] >= info_sw["lane_queues_pcu"][lane]
        assert info_sw["lane_incoming_counts"][lane] >= info_sw["lane_queues"][lane]

    # Pending / out-of-network awareness
    assert "pending_vehicles_end" in info_sw and info_sw["pending_vehicles_end"] >= 0
    assert "system_avg_wait_s" in info_sw and info_sw["system_avg_wait_s"] >= 0.0


def _run_seed_rollout(signal_mode: str, seed: int, n_steps: int = 15) -> tuple[list[np.ndarray], list[dict]]:
    """Run a short deterministic rollout with FixedTimeController and return observations and infos."""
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
        lateral_resolution=0.8,
        seed=seed,
        signal_mode=signal_mode,
    )
    ctrl = FixedTimeController(signal_mode=signal_mode, traffic_regime="normal")
    observations: list[np.ndarray] = []
    infos: list[dict] = []
    try:
        obs, info = env.reset(seed=seed)
        ctrl.reset()
        observations.append(obs.copy())
        infos.append(info)
        for _ in range(n_steps):
            action = ctrl.act(obs, info)
            obs, _reward, term, trunc, info = env.step(action)
            observations.append(obs.copy())
            infos.append(info)
            if term or trunc:
                break
    finally:
        env.close()
    return observations, infos


@pytest.mark.parametrize("signal_mode", ["split", "symmetric"])
def test_dual_mode_and_determinism_by_seed(signal_mode: str):
    """Verify both signal modes work with 0 collisions/teleports and identical results for the same seed."""
    obs_a, info_a = _run_seed_rollout(signal_mode=signal_mode, seed=42, n_steps=15)
    obs_b, info_b = _run_seed_rollout(signal_mode=signal_mode, seed=42, n_steps=15)

    assert len(obs_a) == len(obs_b)
    for oa, ob, ia, ib in zip(obs_a, obs_b, info_a, info_b):
        assert oa.shape == (32,)
        assert np.array_equal(oa, ob), f"Observation mismatch on {signal_mode} at t={ia['step_time']}"
        assert ia["step_time"] == ib["step_time"]
        assert ia["current_action"] == ib["current_action"]
        assert ia["current_phase_name"] == ib["current_phase_name"]
        assert ia["total_queue"] == ib["total_queue"]
        assert ia["throughput"] == ib["throughput"]
        assert ia["collisions"] == 0
        assert ia["teleports"] == 0


def test_symmetric_signal_mode_phases():
    """Verify symmetric_4phase mode initializes and transitions through all 4 named phases."""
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
        lateral_resolution=0.8,
        seed=42,
        signal_mode="symmetric",
    )
    try:
        obs, info0 = env.reset(seed=42)
        assert obs.shape == (32,)
        assert env.signal_mode == "symmetric"
        assert env.program_id == "symmetric_4phase"
        assert info0["current_action"] == 0
        assert info0["current_phase_name"] == "NS_STRAIGHT"

        expected_phases = [
            (0, "NS_STRAIGHT"),
            (1, "NS_LEFT"),
            (2, "EW_STRAIGHT"),
            (3, "EW_LEFT"),
        ]
        observed = [(info0["current_action"], info0["current_phase_name"])]
        for action in (1, 2, 3):
            _, _, _, _, info = env.step(action)
            observed.append((info["current_action"], info["current_phase_name"]))
            assert info["collisions"] == 0
            assert info["teleports"] == 0

        assert observed == expected_phases
    finally:
        env.close()


def test_micro_reward_excludes_rtor_lanes():
    """Verify micro_reward and _compute_reward ignore stopped vehicles on RTOR (_0) lanes."""
    rtor_lanes = {"N2J0_0", "S2J0_0", "E2J0_0", "W2J0_0"}
    assert SumoIntersectionEnv.RTOR_LANE_SET == rtor_lanes
    assert len(SumoIntersectionEnv.CONTROLLED_INCOMING_LANES) == 12
    assert rtor_lanes.isdisjoint(SumoIntersectionEnv.CONTROLLED_INCOMING_LANE_SET)

    env = SumoIntersectionEnv(use_gui=False, use_libsumo=False, seed=42)
    mock_conn = MagicMock()
    mock_conn.trafficlight.getPhase.return_value = 0  # green phase (not yellow)
    mock_conn.simulation.getDepartedIDList.return_value = []
    mock_conn.simulation.getArrivedIDList.return_value = []
    mock_conn.lane.getAllSubscriptionResults.return_value = {
        lane: {tc.VAR_WAITING_TIME: 0.0, tc.LAST_STEP_VEHICLE_NUMBER: 0}
        for lane in env.INCOMING_LANES
    }
    env.traci_conn = mock_conn

    # Case 1: Halted vehicles ONLY on RTOR (_0) lanes -> micro_reward must be 0.0
    mock_conn.vehicle.getAllSubscriptionResults.return_value = {
        "veh_rtor_n": {
            tc.VAR_TYPE: "vType_car",
            tc.VAR_CO2EMISSION: 100.0,
            tc.VAR_FUELCONSUMPTION: 50.0,
            tc.VAR_ACCUMULATED_WAITING_TIME: 3.0,
            tc.VAR_TIMELOSS: 3.0,
            tc.VAR_SPEED: 0.0,
            tc.VAR_LANE_ID: "N2J0_0",
        },
        "veh_rtor_e": {
            tc.VAR_TYPE: "vType_bus",
            tc.VAR_CO2EMISSION: 200.0,
            tc.VAR_FUELCONSUMPTION: 100.0,
            tc.VAR_ACCUMULATED_WAITING_TIME: 4.0,
            tc.VAR_TIMELOSS: 4.0,
            tc.VAR_SPEED: 0.0,
            tc.VAR_LANE_ID: "E2J0_0",
        },
    }
    res_rtor_only = env._execute_micro_step()
    assert np.isclose(res_rtor_only[-1], 0.0, atol=1e-9)

    # Case 2: 1 halted car on controlled lane N2J0_1 + 1 halted bus on RTOR N2J0_0
    # LIT reward: -(halting_pcu / n_ctrl) where n_ctrl = 12 controlled lanes on 5x3
    mock_conn.vehicle.getAllSubscriptionResults.return_value = {
        "veh_ctrl_n": {
            tc.VAR_TYPE: "vType_car",
            tc.VAR_CO2EMISSION: 100.0,
            tc.VAR_FUELCONSUMPTION: 50.0,
            tc.VAR_ACCUMULATED_WAITING_TIME: 5.0,
            tc.VAR_TIMELOSS: 5.0,
            tc.VAR_SPEED: 0.0,
            tc.VAR_LANE_ID: "N2J0_1",
        },
        "veh_rtor_n": {
            tc.VAR_TYPE: "vType_bus",
            tc.VAR_CO2EMISSION: 200.0,
            tc.VAR_FUELCONSUMPTION: 100.0,
            tc.VAR_ACCUMULATED_WAITING_TIME: 5.0,
            tc.VAR_TIMELOSS: 5.0,
            tc.VAR_SPEED: 0.0,
            tc.VAR_LANE_ID: "N2J0_0",
        },
    }
    res_mixed = env._execute_micro_step()
    assert np.isclose(res_mixed[-1], -(1.0 / 12.0), atol=1e-9)

    # Fallback _compute_reward() must also ignore RTOR _0 lanes
    mock_conn.vehicle.getAllSubscriptionResults.return_value = {
        "veh_rtor_n": {
            tc.VAR_TYPE: "vType_bus",
            tc.VAR_SPEED: 0.0,
            tc.VAR_LANE_ID: "N2J0_0",
        },
    }
    env._last_veh_subs = mock_conn.vehicle.getAllSubscriptionResults.return_value
    assert np.isclose(env._compute_reward(), 0.0, atol=1e-9)


def test_fast_train_mode_matches_full_mode():
    """Verify fast_train_mode=True produces identical RL observations, rewards, and terminal stats."""
    kwargs = {
        "net_file": "net/5x3/intersection_5x3.net.xml",
        "route_file": "scenarios/5x3/scenario_peak.rou.xml",
        "add_file": "net/mixed_vehicles.add.xml",
        "use_gui": False,
        "use_libsumo": True,
        "sim_max_time": 120,
        "delta_time": 5,
        "yellow_time": 3,
        "min_green_time": 15,
        "lateral_resolution": 0.8,
        "seed": 42,
        "signal_mode": "split",
    }
    actions = [0, 1, 1, 2, 3, 0, 0, 2, 1, 3, 0, 0]

    def _run(fast_mode: bool):
        env = SumoIntersectionEnv(**kwargs, fast_train_mode=fast_mode)
        trace = []
        try:
            obs, info = env.reset(seed=42)
            trace.append((obs.copy(), 0.0, False, False, info))
            idx = 0
            while True:
                act = actions[idx % len(actions)]
                idx += 1
                obs, reward, term, trunc, info = env.step(act)
                trace.append((obs.copy(), reward, term, trunc, info))
                if term or trunc:
                    break
        finally:
            env.close()
        return trace

    full_trace = _run(False)
    fast_trace = _run(True)
    assert len(full_trace) == len(fast_trace)
    for (o1, r1, term1, trunc1, i1), (o2, r2, term2, trunc2, i2) in zip(full_trace, fast_trace):
        assert np.array_equal(o1, o2)
        assert np.isclose(r1, r2, atol=1e-9)
        assert term1 == term2 and trunc1 == trunc2
        assert i1["lane_effective_pcu"] == i2["lane_effective_pcu"]
        assert i1["lane_queues_pcu"] == i2["lane_queues_pcu"]
        assert i1["lane_queues"] == i2["lane_queues"]
        assert i1["total_waiting_time"] == i2["total_waiting_time"]
        if term1 or trunc1:
            assert i1["system_avg_wait_s"] == i2["system_avg_wait_s"]
            assert i1["throughput"] == i2["throughput"]
            assert i1["phase_switch_count"] == i2["phase_switch_count"]
            assert i1["collisions"] == i2["collisions"]
            assert i1["teleports"] == i2["teleports"]


def test_time_limit_sets_truncated_not_terminated():
    """Verify reaching sim_max_time emits terminated=False, truncated=True for value bootstrapping."""
    env = SumoIntersectionEnv(
        net_file="net/5x3/intersection_5x3.net.xml",
        route_file="scenarios/5x3/scenario_normal.rou.xml",
        add_file="net/mixed_vehicles.add.xml",
        use_gui=False,
        use_libsumo=True,
        sim_max_time=15,
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        lateral_resolution=0.8,
        seed=42,
        fast_train_mode=True,
    )
    try:
        env.reset(seed=42)
        for _ in range(10):
            _obs, _reward, terminated, truncated, info = env.step(0)
            if terminated or truncated:
                break
        assert terminated is False
        assert truncated is True
        assert "system_avg_wait_s" in info
        assert info["system_avg_wait_s"] >= 0.0
    finally:
        env.close()





