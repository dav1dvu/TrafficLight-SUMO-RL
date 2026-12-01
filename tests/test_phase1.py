"""Phase 1 Validation Suite for 5x3 Mixed Traffic SUMO Intersection with RTOR.

Validates:
  1. Network topology: 16 incoming lanes, 16 outgoing lanes, 16 signal links (0..15),
     N/S 5-lane rules (0:R, 1..3:S, 4:L), E/W 3-lane rules (0:R, 1:S, 2:L),
     RTOR 's' states on links [0, 5, 8, 13], and both split_4phase / symmetric_4phase programs.
  2. 4 canonical scenarios (normal, peak, asym, dynamic_wave) with 3-class fleet
     (70% motorcycle, 25% car, 5% bus), axis ratios (60/40 N/S vs E/W; 55/45 for asym),
     and turn ratios (N/S: 70/15/15, E/W: 15/20/65).
  3. RTOR 's' behavior: right-turning vehicles proceed on red when clear and
     yield when blocked ahead on the right-turn lane.
  4. 300s simulation execution on SumoIntersectionEnv (split & symmetric modes)
     with 0 collisions, 0 teleports, obs_dim=40 in [0, 1], and multi-scenario switching.
"""

from __future__ import annotations

import os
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

CANONICAL_SCENARIOS = ["normal", "peak", "asym", "dynamic_wave"]
NET_FILE = os.path.join(PROJECT_ROOT, "net", "intersection.net.xml")
ADD_FILE = os.path.join(PROJECT_ROOT, "net", "mixed_vehicles.add.xml")


def test_network_topology_and_signal_links():
    """Verify 5x3 geometry, 16 incoming/outgoing lanes, 16 links, RTOR 's', and dual tlLogics."""
    tree = ET.parse(NET_FILE)
    root = tree.getroot()

    edge_lanes = {}
    for edge in root.findall("edge"):
        eid = edge.get("id", "")
        if not eid.startswith(":"):
            edge_lanes[eid] = len(edge.findall("lane"))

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
    lane_targets: dict[tuple[str, str], set[tuple[str, str]]] = {}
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
            lane_targets.setdefault((from_edge, from_lane), set()).add((to_edge, to_lane))

    tls_conns.sort(key=lambda x: x[0])
    assert len(tls_conns) == 16, f"Expected 16 signal links, got {len(tls_conns)}"
    assert [c[0] for c in tls_conns] == list(range(16))

    right_turn_indices = [c[0] for c in tls_conns if c[3] == "r"]
    assert right_turn_indices == [0, 5, 8, 13], f"Unexpected right-turn indices: {right_turn_indices}"

    # N/S 5-lane rules: 0:R, 1..3:S, 4:L
    for ns_edge in ("N2J0", "S2J0"):
        assert lane_dirs[(ns_edge, "0")] == {"r"}
        for straight_lane in ("1", "2", "3"):
            assert lane_dirs[(ns_edge, straight_lane)] == {"s"}
        assert lane_dirs[(ns_edge, "4")] == {"l"}

    # E/W 3-lane rules (no shared lanes): 0:R, 1:S, 2:L
    for ew_edge in ("E2J0", "W2J0"):
        assert lane_dirs[(ew_edge, "0")] == {"r"}
        assert lane_dirs[(ew_edge, "1")] == {"s"}
        assert lane_dirs[(ew_edge, "2")] == {"l"}

    assert lane_targets[("N2J0", "4")] == {("J02E", "2")}
    assert lane_targets[("S2J0", "4")] == {("J02W", "2")}
    assert lane_targets[("E2J0", "0")] == {("J02N", "0")}
    assert lane_targets[("E2J0", "1")] == {("J02W", "1")}
    assert lane_targets[("E2J0", "2")] == {("J02S", "4")}
    assert lane_targets[("W2J0", "0")] == {("J02S", "0")}
    assert lane_targets[("W2J0", "1")] == {("J02E", "1")}
    assert lane_targets[("W2J0", "2")] == {("J02N", "4")}

    # Verify both split_4phase and symmetric_4phase programs with 8 phases and len=16
    programs: dict[str, list[str]] = {}
    for tl in root.findall("tlLogic"):
        if tl.get("id") == "J0":
            pid = tl.get("programID", "")
            programs[pid] = [p.get("state", "") for p in tl.findall("phase")]

    assert "split_4phase" in programs
    assert "symmetric_4phase" in programs

    for pid, phases in programs.items():
        assert len(phases) == 8, f"{pid} expected 8 phases, got {len(phases)}"
        for idx, state in enumerate(phases):
            assert len(state) == 16, f"{pid} phase {idx} state length {len(state)} != 16"

    split_phases = programs["split_4phase"]
    # Phase 0 (NORTH_ALL): G 0..4, s 5,8,13
    assert all(split_phases[0][i] == "G" for i in range(5))
    assert all(split_phases[0][i] == "s" for i in (5, 8, 13))
    # Phase 2 (WEST_ALL): G 13..15, s 0,5,8
    assert all(split_phases[2][i] == "G" for i in range(13, 16))
    assert all(split_phases[2][i] == "s" for i in (0, 5, 8))
    # Phase 4 (SOUTH_ALL): G 8..12, s 0,5,13
    assert all(split_phases[4][i] == "G" for i in range(8, 13))
    assert all(split_phases[4][i] == "s" for i in (0, 5, 13))
    # Phase 6 (EAST_ALL): G 5..7, s 0,8,13
    assert all(split_phases[6][i] == "G" for i in range(5, 8))
    assert all(split_phases[6][i] == "s" for i in (0, 8, 13))

    sym_phases = programs["symmetric_4phase"]
    # Phase 0 (NS_STRAIGHT): G 0..3,8..11, s 5,13
    assert all(sym_phases[0][i] == "G" for i in (0, 1, 2, 3, 8, 9, 10, 11))
    assert all(sym_phases[0][i] == "s" for i in (5, 13))
    # Phase 2 (NS_LEFT): G 4,12, s 0,5,8,13
    assert sym_phases[2][4] == "G" and sym_phases[2][12] == "G"
    assert all(sym_phases[2][i] == "s" for i in (0, 5, 8, 13))
    # Phase 4 (EW_STRAIGHT): G 5,6,13,14, s 0,8
    assert all(sym_phases[4][i] == "G" for i in (5, 6, 13, 14))
    assert all(sym_phases[4][i] == "s" for i in (0, 8))
    # Phase 6 (EW_LEFT): G 7,15, s 0,5,8,13
    assert sym_phases[6][7] == "G" and sym_phases[6][15] == "G"
    assert all(sym_phases[6][i] == "s" for i in (0, 5, 8, 13))


@pytest.mark.parametrize("scenario", CANONICAL_SCENARIOS)
def test_scenario_fleet_and_turn_ratios(scenario: str):
    """Verify 3-class fleet (70/25/5), axis ratios, and N/S (70/15/15) vs E/W (15/20/65) turns."""
    rou_file = os.path.join(PROJECT_ROOT, "scenarios", f"scenario_{scenario}.rou.xml")
    assert os.path.exists(rou_file), f"Missing scenario route file: {rou_file}"

    tree = ET.parse(rou_file)
    root = tree.getroot()

    vtype_counts: Counter[str] = Counter()
    axis_counts: Counter[str] = Counter()
    ns_turn_counts: Counter[str] = Counter()
    ew_turn_counts: Counter[str] = Counter()

    turn_map = {
        ("N2J0", "J02S"): "straight", ("N2J0", "J02W"): "right", ("N2J0", "J02E"): "left",
        ("S2J0", "J02N"): "straight", ("S2J0", "J02E"): "right", ("S2J0", "J02W"): "left",
        ("E2J0", "J02W"): "straight", ("E2J0", "J02N"): "right", ("E2J0", "J02S"): "left",
        ("W2J0", "J02E"): "straight", ("W2J0", "J02S"): "right", ("W2J0", "J02N"): "left",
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
        turn = turn_map[edges]
        if edges[0] in ("N2J0", "S2J0"):
            axis_counts["NS"] += 1
            ns_turn_counts[turn] += 1
        else:
            axis_counts["EW"] += 1
            ew_turn_counts[turn] += 1

    total = sum(vtype_counts.values())
    assert total > 5000, f"Expected >5000 vehicles in 3600s scenario '{scenario}', got {total}"

    moto_pct = vtype_counts["vType_motorcycle"] / total
    car_pct = vtype_counts["vType_car"] / total
    bus_pct = vtype_counts["vType_bus"] / total
    assert abs(moto_pct - 0.70) <= 0.02, f"{scenario} moto_pct={moto_pct:.4f}"
    assert abs(car_pct - 0.25) <= 0.02, f"{scenario} car_pct={car_pct:.4f}"
    assert abs(bus_pct - 0.05) <= 0.02, f"{scenario} bus_pct={bus_pct:.4f}"

    expected_ns = 0.55 if scenario == "asym" else 0.60
    ns_axis_pct = axis_counts["NS"] / total
    ew_axis_pct = axis_counts["EW"] / total
    assert abs(ns_axis_pct - expected_ns) <= 0.02, f"{scenario} ns_axis_pct={ns_axis_pct:.4f}"
    assert abs(ew_axis_pct - (1.0 - expected_ns)) <= 0.02, f"{scenario} ew_axis_pct={ew_axis_pct:.4f}"

    ns_total = axis_counts["NS"]
    assert abs(ns_turn_counts["straight"] / ns_total - 0.70) <= 0.02
    assert abs(ns_turn_counts["right"] / ns_total - 0.15) <= 0.02
    assert abs(ns_turn_counts["left"] / ns_total - 0.15) <= 0.02

    ew_total = axis_counts["EW"]
    assert abs(ew_turn_counts["straight"] / ew_total - 0.15) <= 0.02
    assert abs(ew_turn_counts["right"] / ew_total - 0.20) <= 0.02
    assert abs(ew_turn_counts["left"] / ew_total - 0.65) <= 0.02


def test_rtor_proceeds_when_clear_and_yields_when_blocked():
    """Verify RTOR 's' allows right turn on red when clear and yields when blocked ahead."""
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
            "--lateral-resolution", "0.8",
            "--no-warnings", "true",
        ]
        label = f"rtor_test_{os.getpid()}"
        traci.start(cmd, label=label)
        conn = traci.getConnection(label)
        try:
            # Keep Phase 0 (NORTH_ALL in split_4phase): East-West is RED with 's' on link 5
            conn.trafficlight.setProgram("J0", "split_4phase")
            conn.trafficlight.setPhase("J0", 0)
            clear_entered_j02n = False
            blocked_waiting_at_35 = False

            for t in range(45):
                conn.simulationStep()
                active_ids = conn.vehicle.getIDList()
                if "blocker_r" in active_ids:
                    conn.vehicle.setSpeed("blocker_r", 0.0)
                if "rtor_clear" in active_ids and conn.vehicle.getRoadID("rtor_clear") == "J02N":
                    clear_entered_j02n = True
                if t == 35 and "rtor_blocked" in active_ids:
                    blocked_waiting_at_35 = (
                        conn.vehicle.getRoadID("rtor_blocked") == "E2J0"
                        and conn.vehicle.getSpeed("rtor_blocked") < 0.2
                    )

            assert clear_entered_j02n, "Right-turning vehicle failed to proceed on red ('s') when clear"
            assert blocked_waiting_at_35, "Right-turning vehicle failed to yield behind blocked vehicle on red"
        finally:
            conn.close()


@pytest.mark.parametrize("signal_mode", ["split", "symmetric"])
def test_phase1_300s_smoke_and_multi_scenario(signal_mode: str):
    """Verify 300s simulation on 5x3 network with 0 collisions/teleports and 40D obs."""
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
        assert env.action_space.n == 4
        assert env.observation_space.shape == (40,)

        obs, info = env.reset(seed=42)
        assert obs.shape == (40,)
        assert np.all(obs >= 0.0) and np.all(obs <= 1.0)

        action_sequence = [0, 1, 2, 3]
        while env.sim_step < 300:
            current_action = action_sequence[(env.sim_step // 40) % 4]
            obs, _reward, terminated, truncated, info = env.step(current_action)
            assert obs.shape == (40,)
            assert np.all(obs >= 0.0) and np.all(obs <= 1.0)
            assert info["collisions"] == 0, f"Collision at t={info['step_time']}"
            assert info["teleports"] == 0, f"Teleport at t={info['step_time']}"
            assert len(info["lane_queues_pcu"]) == 16
            assert len(info["outflow_lane_pcu"]) == 16
            assert "active_buses" in info
            assert info["total_queue_m"] >= 0.0
            if terminated or truncated:
                break

        for sc in ["peak", "asym", "dynamic_wave"]:
            obs_sc, info_sc = env.reset(options={"scenario": sc})
            assert obs_sc.shape == (40,)
            for _ in range(3):
                obs_sc, _, _, _, info_sc = env.step(0)
                assert info_sc["collisions"] == 0
                assert info_sc["teleports"] == 0
    finally:
        env.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
