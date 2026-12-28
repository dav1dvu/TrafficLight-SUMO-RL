"""Phase 1 Validation Suite for 5x3 Mixed Traffic SUMO Intersection with RTOR.

Validates:
  1. Network topology: 16 incoming lanes, 16 outgoing lanes, 16 signal links,
     N/S 5-lane rules (0:R, 1..3:S, 4:L), E/W 3-lane rules (0:R, 1:S, 2:L),
     and RTOR 's' states on links [0, 5, 8, 13] in both split_4phase and symmetric_4phase.
  2. 2 canonical scenarios (normal, peak) with 3-class fleet
     (nominal 70% motorcycle, 25% car, 5% bus with +-5 pp per-scenario perturbation & bus >= 1%),
     60/40 N-S/E-W axis split, and N/S (60/20/20) + E/W (20/20/60) turn ratios.
  3. RTOR 's' behavior: right-turning vehicles proceed on red when clear and
     yield when blocked by a stopped vehicle ahead on the right-turn lane.
  4. 300s simulation execution on SumoIntersectionEnv with 0 collisions,
     0 teleports, obs_dim=32 in [0, 1], and multi-scenario / dual-mode switching.
"""

from __future__ import annotations

import os
import random
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter

import numpy as np
import pytest
import sumolib
import traci

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from env.sumo_env import SumoIntersectionEnv
from scenarios.generate_scenarios import (
    SCENARIO_SEED_OFFSETS,
    sample_fleet_mix,
)

CANONICAL_SCENARIOS = ["normal", "peak"]
NET_FILE = os.path.join(PROJECT_ROOT, "net", "5x3", "intersection_5x3.net.xml")
ADD_FILE = os.path.join(PROJECT_ROOT, "net", "mixed_vehicles.add.xml")


def test_network_topology_and_signal_links():
    """Verify 5x3 geometry, 16 incoming/outgoing lanes, 16 links, and RTOR 's' phases."""
    tree = ET.parse(NET_FILE)
    root = tree.getroot()

    edge_lanes = {}
    for edge in root.findall("edge"):
        eid = edge.get("id", "")
        if not eid.startswith(":"):
            lanes = edge.findall("lane")
            edge_lanes[eid] = len(lanes)
            for lane in lanes:
                assert float(lane.get("width", "0")) == pytest.approx(3.75, abs=1e-3), (
                    f"{lane.get('id')} expected width 3.75m, got {lane.get('width')}"
                )

    expected_incoming = {"N2J0": 5, "S2J0": 5, "E2J0": 3, "W2J0": 3}
    expected_outgoing = {"J02N": 5, "J02S": 5, "J02E": 3, "J02W": 3}

    for eid, n_lanes in expected_incoming.items():
        assert edge_lanes.get(eid) == n_lanes, f"{eid} expected {n_lanes} lanes, got {edge_lanes.get(eid)}"
    for eid, n_lanes in expected_outgoing.items():
        assert edge_lanes.get(eid) == n_lanes, f"{eid} expected {n_lanes} lanes, got {edge_lanes.get(eid)}"

    assert sum(expected_incoming.values()) == 16
    assert sum(expected_outgoing.values()) == 16

    tls_conns = []
    lane_dirs: dict[tuple[str, str], set[str]] = {}
    lane_targets: dict[str, set[str]] = {}
    for conn in root.findall("connection"):
        if conn.get("tl") == "J0":
            link_idx = int(conn.get("linkIndex", -1))
            from_edge = conn.get("from", "")
            from_lane = conn.get("fromLane", "")
            to_edge = conn.get("to", "")
            to_lane = conn.get("toLane", "")
            direction = conn.get("dir", "")
            tls_conns.append((link_idx, from_edge, from_lane, direction))
            lane_dirs.setdefault((from_edge, from_lane), set()).add(direction)
            lane_targets.setdefault(f"{from_edge}_{from_lane}", set()).add(f"{to_edge}_{to_lane}")

    tls_conns.sort(key=lambda x: x[0])
    assert len(tls_conns) == 16, f"Expected 16 signal links, got {len(tls_conns)}"
    assert [c[0] for c in tls_conns] == list(range(16))

    expected_lane_targets = {
        "N2J0_0": {"J02W_0"},
        "N2J0_1": {"J02S_1"},
        "N2J0_2": {"J02S_2"},
        "N2J0_3": {"J02S_3"},
        "N2J0_4": {"J02E_2"},
        "S2J0_0": {"J02E_0"},
        "S2J0_1": {"J02N_1"},
        "S2J0_2": {"J02N_2"},
        "S2J0_3": {"J02N_3"},
        "S2J0_4": {"J02W_2"},
        "E2J0_0": {"J02N_0"},
        "E2J0_1": {"J02W_1"},
        "E2J0_2": {"J02S_4"},
        "W2J0_0": {"J02S_0"},
        "W2J0_1": {"J02E_1"},
        "W2J0_2": {"J02N_4"},
    }
    assert lane_targets == expected_lane_targets, f"Unexpected lane_targets: {lane_targets}"

    right_turn_indices = [c[0] for c in tls_conns if c[3] == "r"]
    assert right_turn_indices == [0, 5, 8, 13], f"Unexpected right-turn indices: {right_turn_indices}"

    # N/S 5-lane rules: 0:R, 1..3:S, 4:L
    for ns_edge in ("N2J0", "S2J0"):
        assert lane_dirs[(ns_edge, "0")] == {"r"}
        for straight_lane in ("1", "2", "3"):
            assert lane_dirs[(ns_edge, straight_lane)] == {"s"}
        assert lane_dirs[(ns_edge, "4")] == {"l"}

    # E/W 3-lane rules: 0:R, 1:S, 2:L (dedicated lanes, no shared lanes)
    for ew_edge in ("E2J0", "W2J0"):
        assert lane_dirs[(ew_edge, "0")] == {"r"}
        assert lane_dirs[(ew_edge, "1")] == {"s"}
        assert lane_dirs[(ew_edge, "2")] == {"l"}

    # Verify both 8-phase programs (split_4phase & symmetric_4phase) with len=16 and RTOR 's'
    programs: dict[str, list[str]] = {}
    for tl in root.findall("tlLogic"):
        if tl.get("id") == "J0":
            prog_id = tl.get("programID", "")
            programs[prog_id] = [p.get("state", "") for p in tl.findall("phase")]

    assert "split_4phase" in programs, "Missing split_4phase tlLogic in intersection.net.xml"
    assert "symmetric_4phase" in programs, "Missing symmetric_4phase tlLogic in intersection.net.xml"

    for prog_id, phases in programs.items():
        assert len(phases) == 8, f"{prog_id} expected 8 phases, got {len(phases)}"
        for idx, state in enumerate(phases):
            assert len(state) == 16, f"{prog_id} phase {idx} state length {len(state)} != 16"

    split_p = programs["split_4phase"]
    # Phase 0: NORTH_ALL (G at 0..4, s at 5,8,13)
    assert all(split_p[0][i] == "G" for i in range(5))
    assert all(split_p[0][i] == "s" for i in (5, 8, 13))
    # Phase 2: EAST_ALL (G at 5..7, s at 0,8,13)
    assert all(split_p[2][i] == "G" for i in range(5, 8))
    assert all(split_p[2][i] == "s" for i in (0, 8, 13))
    # Phase 4: SOUTH_ALL (G at 8..12, s at 0,5,13)
    assert all(split_p[4][i] == "G" for i in range(8, 13))
    assert all(split_p[4][i] == "s" for i in (0, 5, 13))
    # Phase 6: WEST_ALL (G at 13..15, s at 0,5,8)
    assert all(split_p[6][i] == "G" for i in range(13, 16))
    assert all(split_p[6][i] == "s" for i in (0, 5, 8))

    sym_p = programs["symmetric_4phase"]
    assert all(sym_p[0][i] == "G" for i in (*range(4), *range(8, 12)))
    assert all(sym_p[0][i] == "s" for i in (5, 13))
    assert all(sym_p[2][i] == "G" for i in (4, 12))
    assert all(sym_p[2][i] == "s" for i in (0, 5, 8, 13))
    assert all(sym_p[4][i] == "G" for i in (5, 6, 13, 14))
    assert all(sym_p[4][i] == "s" for i in (0, 8))
    assert all(sym_p[6][i] == "G" for i in (7, 15))
    assert all(sym_p[6][i] == "s" for i in (0, 5, 8, 13))


@pytest.mark.parametrize("scenario", CANONICAL_SCENARIOS)
def test_scenario_fleet_and_turn_ratios(scenario: str):
    """Verify 3-class fleet (70/25/5), axis split (60/40 normal/peak), and turn ratios."""
    rou_file = os.path.join(PROJECT_ROOT, "scenarios", "5x3", f"scenario_{scenario}.rou.xml")
    assert os.path.exists(rou_file), f"Missing scenario route file: {rou_file}"

    tree = ET.parse(rou_file)
    root = tree.getroot()

    vtype_counts: Counter[str] = Counter()
    ns_turns: Counter[str] = Counter()
    ew_turns: Counter[str] = Counter()

    turn_map = {
        ("N2J0", "J02S"): ("NS", "straight"), ("N2J0", "J02W"): ("NS", "right"), ("N2J0", "J02E"): ("NS", "left"),
        ("S2J0", "J02N"): ("NS", "straight"), ("S2J0", "J02E"): ("NS", "right"), ("S2J0", "J02W"): ("NS", "left"),
        ("E2J0", "J02W"): ("EW", "straight"), ("E2J0", "J02N"): ("EW", "right"), ("E2J0", "J02S"): ("EW", "left"),
        ("W2J0", "J02E"): ("EW", "straight"), ("W2J0", "J02S"): ("EW", "right"), ("W2J0", "J02N"): ("EW", "left"),
    }

    route_defs = {
        r.get("id", ""): tuple(r.get("edges", "").split())
        for r in root.findall("route")
    }

    for veh in root.findall("vehicle"):
        vtype_counts[veh.get("type", "")] += 1
        route_id = veh.get("route", "")
        edges = route_defs.get(route_id)
        if edges is None:
            route_el = veh.find("route")
            assert route_el is not None, f"Vehicle missing route definition: {veh.get('id')}"
            edges = tuple(route_el.get("edges", "").split())
        axis, turn = turn_map[edges]
        if axis == "NS":
            ns_turns[turn] += 1
        else:
            ew_turns[turn] += 1

    total = sum(vtype_counts.values())
    assert total > 5000, f"Expected >5000 vehicles in 3600s scenario '{scenario}', got {total}"

    moto_pct = vtype_counts["vType_motorcycle"] / total
    car_pct = vtype_counts["vType_car"] / total
    bus_pct = vtype_counts["vType_bus"] / total
    target_moto, target_car, target_bus = sample_fleet_mix(
        random.Random(42 + SCENARIO_SEED_OFFSETS[scenario])
    )
    assert 0.65 <= target_moto <= 0.75
    assert 0.20 <= target_car <= 0.30
    assert 0.01 <= target_bus <= 0.10
    assert abs(moto_pct - target_moto) <= 0.02, f"{scenario} moto_pct={moto_pct:.4f} vs target={target_moto:.4f}"
    assert abs(car_pct - target_car) <= 0.02, f"{scenario} car_pct={car_pct:.4f} vs target={target_car:.4f}"
    assert abs(bus_pct - target_bus) <= 0.02, f"{scenario} bus_pct={bus_pct:.4f} vs target={target_bus:.4f}"

    ns_total = sum(ns_turns.values())
    ew_total = sum(ew_turns.values())
    ns_share = ns_total / total
    assert abs(ns_share - 0.60) <= 0.02, f"{scenario} expected 60/40 axis split, got ns_share={ns_share:.4f}"
    if scenario == "normal":
        assert abs(total - 8000) <= 250, f"normal expected ~8000 veh/h, got {total}"
    elif scenario == "peak":
        assert abs(total - 14800) <= 400, f"peak expected ~14800 veh/h, got {total}"

    # N/S: 60% straight / 20% right / 20% left
    assert abs((ns_turns["straight"] / ns_total) - 0.60) <= 0.025
    assert abs((ns_turns["right"] / ns_total) - 0.20) <= 0.025
    assert abs((ns_turns["left"] / ns_total) - 0.20) <= 0.025

    # E/W: 20% straight / 20% right / 60% left
    assert abs((ew_turns["straight"] / ew_total) - 0.20) <= 0.025
    assert abs((ew_turns["right"] / ew_total) - 0.20) <= 0.025
    assert abs((ew_turns["left"] / ew_total) - 0.60) <= 0.025


def test_fleet_mix_perturbation_bounds_and_non_fixed():
    """Verify +-5 pp per-scenario/seed fleet mix stays within bounds, sums to 1, and varies across seeds."""
    samples = [sample_fleet_mix(random.Random(s)) for s in range(200)]
    for m, c, b in samples:
        assert 0.65 <= m <= 0.75
        assert 0.20 <= c <= 0.30
        assert 0.01 <= b <= 0.10
        assert abs((m + c + b) - 1.0) < 1e-12
    assert len({round(m, 4) for m, _, _ in samples}) > 50, "Fleet mix must vary across seeds"


@pytest.mark.parametrize(
    "signal_mode,program_id",
    [
        ("split", "split_4phase"),
        ("symmetric", "symmetric_4phase"),
    ],
)
def test_rtor_proceeds_when_clear_and_yields_when_blocked(signal_mode: str, program_id: str):
    """Verify RTOR 's' allows right turn on red when clear and yields when blocked in both modes."""
    with tempfile.TemporaryDirectory() as td:
        rou_file = os.path.join(td, "rtor_test.rou.xml")
        with open(rou_file, "w", encoding="utf-8") as f:
            f.write(
                """<routes>
    <route id="r_E_R" edges="E2J0 J02N"/>
    <vehicle id="rtor_clear" type="vType_car" route="r_E_R" depart="0" departLane="0" departPos="360" departSpeed="max"/>
    <vehicle id="blocker_r" type="vType_car" route="r_E_R" depart="20" departLane="0" departPos="385" departSpeed="0"/>
    <vehicle id="rtor_blocked" type="vType_car" route="r_E_R" depart="22" departLane="0" departPos="360" departSpeed="max"/>
</routes>"""
            )

        cmd = [
            sumolib.checkBinary("sumo"),
            "-n", NET_FILE,
            "-r", rou_file,
            "-a", ADD_FILE,
            "--lateral-resolution", "0.75",
            "--no-warnings", "true",
        ]
        label = f"rtor_test_{signal_mode}_{os.getpid()}"
        traci.start(cmd, label=label)
        conn = traci.getConnection(label)
        try:
            # Phase 0 in both split_4phase (NORTH_ALL) and symmetric_4phase (NS_STRAIGHT) gives E2J0_0 RTOR 's' (link 5)
            conn.trafficlight.setProgram("J0", program_id)
            conn.trafficlight.setPhase("J0", 0)
            clear_entered_j02n = False
            blocked_waiting_at_35 = False

            for t in range(45):
                if t >= 20 and "blocker_r" in conn.vehicle.getIDList():
                    conn.vehicle.setSpeed("blocker_r", 0.0)
                conn.simulationStep()
                active_ids = conn.vehicle.getIDList()
                if "rtor_clear" in active_ids and conn.vehicle.getRoadID("rtor_clear") == "J02N":
                    clear_entered_j02n = True
                if t == 35 and "rtor_blocked" in active_ids:
                    blocked_waiting_at_35 = (
                        conn.vehicle.getRoadID("rtor_blocked") == "E2J0"
                        and conn.vehicle.getSpeed("rtor_blocked") < 0.2
                    )

            assert clear_entered_j02n, f"[{signal_mode}] Right-turning vehicle failed to proceed on red ('s') when clear"
            assert blocked_waiting_at_35, f"[{signal_mode}] Right-turning vehicle failed to yield behind stopped vehicle on red"
        finally:
            conn.close()


@pytest.mark.parametrize("signal_mode", ["split", "symmetric"])
def test_phase1_300s_smoke_and_multi_scenario(signal_mode: str):
    """Verify 300s simulation on 5x3 network with 0 collisions/teleports and 32D obs for both signal modes."""
    env = SumoIntersectionEnv(
        net_file="net/5x3/intersection_5x3.net.xml",
        route_file="scenarios/5x3/scenario_normal.rou.xml",
        add_file="net/mixed_vehicles.add.xml",
        use_gui=False,
        sim_max_time=3600,
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        lateral_resolution=0.75,
        seed=42,
        signal_mode=signal_mode,
    )
    try:
        assert env.action_space.n == 4
        assert env.observation_space.shape == (32,)

        obs, _info = env.reset(seed=42)
        assert obs.shape == (32,)
        assert np.all(obs >= 0.0) and np.all(obs <= 1.0)

        action_sequence = [0, 1, 2, 3]
        while env.sim_step < 300:
            current_action = action_sequence[(env.sim_step // 40) % 4]
            obs, _reward, terminated, truncated, info = env.step(current_action)
            assert obs.shape == (32,)
            assert np.all(obs >= 0.0) and np.all(obs <= 1.0)
            assert info["collisions"] == 0, f"Collision at t={info['step_time']}"
            assert info["teleports"] == 0, f"Teleport at t={info['step_time']}"
            assert len(info["lane_queues_pcu"]) == 16
            assert len(info["outflow_lane_pcu"]) == 16
            assert "active_buses" in info
            assert info["total_queue_m"] >= 0.0
            if terminated or truncated:
                break

        for sc in ["peak"]:
            obs_sc, info_sc = env.reset(options={"scenario": sc})
            assert obs_sc.shape == (32,)
            for _ in range(3):
                obs_sc, _, _, _, info_sc = env.step(0)
                assert info_sc["collisions"] == 0
                assert info_sc["teleports"] == 0
    finally:
        env.close()


def test_motorcycles_two_abreast_in_single_lane():
    """Verify multi-abreast (up to 3-abreast on 3.75m lane) motorcycles on both axes over 300s with 0 collisions/teleports."""
    rou_file = os.path.join(PROJECT_ROOT, "scenarios", "5x3", "scenario_normal.rou.xml")
    cmd = [
        sumolib.checkBinary("sumo"),
        "-n", NET_FILE,
        "-r", rou_file,
        "-a", ADD_FILE,
        "--lateral-resolution", "0.75",
        "--no-warnings", "true",
    ]
    label = f"moto_abreast_test_{os.getpid()}"
    traci.start(cmd, label=label)
    conn = traci.getConnection(label)
    try:
        conn.trafficlight.setProgram("J0", "split_4phase")
        ns_lanes = ("N2J0_1", "N2J0_2", "N2J0_3", "S2J0_1", "S2J0_2", "S2J0_3")
        ew_lanes = ("E2J0_1", "E2J0_2", "W2J0_1", "W2J0_2")
        total_collisions = 0
        total_teleports = 0
        ns_abreast = False
        ew_abreast = False
        max_in_slice = 0

        for _ in range(300):
            conn.simulationStep()
            total_collisions += conn.simulation.getCollidingVehiclesNumber()
            total_teleports += conn.simulation.getStartingTeleportNumber()

            for axis, lanes in (("NS", ns_lanes), ("EW", ew_lanes)):
                for lane_id in lanes:
                    in_lane = []
                    for vid in conn.lane.getLastStepVehicleIDs(lane_id):
                        if conn.vehicle.getTypeID(vid) != "vType_motorcycle":
                            continue
                        lat = conn.vehicle.getLateralLanePosition(vid)
                        if abs(lat) <= 1.50:
                            long_pos = conn.vehicle.getLanePosition(vid)
                            in_lane.append((long_pos, lat))

                    for i in range(len(in_lane)):
                        long_i, lat_i = in_lane[i]
                        slice_count = 1
                        for j in range(len(in_lane)):
                            if i == j:
                                continue
                            long_j, lat_j = in_lane[j]
                            if 0.0 <= (long_j - long_i) < 1.9:
                                slice_count += 1
                                if abs(lat_i - lat_j) >= 0.85:
                                    if axis == "NS":
                                        ns_abreast = True
                                    else:
                                        ew_abreast = True
                        max_in_slice = max(max_in_slice, slice_count)

        assert total_collisions == 0, f"Unexpected collisions: {total_collisions}"
        assert total_teleports == 0, f"Unexpected teleports: {total_teleports}"
        assert ns_abreast, "Expected genuine in-lane abreast motorcycles on N-S axis"
        assert ew_abreast, "Expected genuine in-lane abreast motorcycles on E-W axis"
        assert max_in_slice <= 3, f"Expected <=3 in-lane motorcycles within <1.9m slice on 3.75m lane, got {max_in_slice}"
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
