"""Phase 1 Validation Suite for 5x2 Mixed Traffic SUMO Intersection with RTOR.

Validates:
  1. Network topology: 14 incoming lanes, 14 outgoing lanes, 18 signal links,
     N/S 5-lane rules (0:R, 1..3:S, 4:L), E/W 2-lane rules (0:S+R, 1:S+L),
     and RTOR 's' states on links [0, 5, 9, 14].
  2. 4 canonical scenarios (normal, peak, asym, dynamic_wave) with 3-class fleet
     (80% motorcycle, 15% car, 5% bus) and 70/15/15 turn ratios.
  3. RTOR 's' behavior: right-turning vehicles proceed on red when clear and
     yield when blocked by a straight vehicle on the shared lane.
  4. 300s simulation execution on SumoIntersectionEnv with 0 collisions,
     0 teleports, obs_dim=36 in [0, 1], and multi-scenario switching.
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
    """Verify 5x2 geometry, 14 incoming/outgoing lanes, 18 links, and RTOR 's' phases."""
    tree = ET.parse(NET_FILE)
    root = tree.getroot()

    edge_lanes = {}
    for edge in root.findall("edge"):
        eid = edge.get("id", "")
        if not eid.startswith(":"):
            edge_lanes[eid] = len(edge.findall("lane"))

    expected_incoming = {"N2J0": 5, "S2J0": 5, "E2J0": 2, "W2J0": 2}
    expected_outgoing = {"J02N": 5, "J02S": 5, "J02E": 2, "J02W": 2}

    for eid, n_lanes in expected_incoming.items():
        assert edge_lanes.get(eid) == n_lanes, f"{eid} expected {n_lanes} lanes, got {edge_lanes.get(eid)}"
    for eid, n_lanes in expected_outgoing.items():
        assert edge_lanes.get(eid) == n_lanes, f"{eid} expected {n_lanes} lanes, got {edge_lanes.get(eid)}"

    assert sum(expected_incoming.values()) == 14
    assert sum(expected_outgoing.values()) == 14

    tls_conns = []
    lane_dirs: dict[tuple[str, str], set[str]] = {}
    for conn in root.findall("connection"):
        if conn.get("tl") == "J0":
            link_idx = int(conn.get("linkIndex", -1))
            from_edge = conn.get("from", "")
            from_lane = conn.get("fromLane", "")
            direction = conn.get("dir", "")
            tls_conns.append((link_idx, from_edge, from_lane, direction))
            lane_dirs.setdefault((from_edge, from_lane), set()).add(direction)

    tls_conns.sort(key=lambda x: x[0])
    assert len(tls_conns) == 18, f"Expected 18 signal links, got {len(tls_conns)}"
    assert [c[0] for c in tls_conns] == list(range(18))

    right_turn_indices = [c[0] for c in tls_conns if c[3] == "r"]
    assert right_turn_indices == [0, 5, 9, 14], f"Unexpected right-turn indices: {right_turn_indices}"

    # N/S 5-lane rules: 0:R, 1..3:S, 4:L
    for ns_edge in ("N2J0", "S2J0"):
        assert lane_dirs[(ns_edge, "0")] == {"r"}
        for straight_lane in ("1", "2", "3"):
            assert lane_dirs[(ns_edge, straight_lane)] == {"s"}
        assert lane_dirs[(ns_edge, "4")] == {"l"}

    # E/W 2-lane rules: 0:S+R, 1:S+L
    for ew_edge in ("E2J0", "W2J0"):
        assert lane_dirs[(ew_edge, "0")] == {"r", "s"}
        assert lane_dirs[(ew_edge, "1")] == {"s", "l"}

    # Verify 8 phases with len=18 and RTOR 's' on right-turn links during red
    phases = []
    for tl in root.findall("tlLogic"):
        if tl.get("id") == "J0":
            phases = [p.get("state", "") for p in tl.findall("phase")]
    assert len(phases) == 8
    for idx, state in enumerate(phases):
        assert len(state) == 18, f"Phase {idx} state length {len(state)} != 18"

    # Phase 0 (NS_STRAIGHT): N/S right turns are 'G', E/W right turns are 's'
    assert phases[0][0] == "G" and phases[0][9] == "G"
    assert phases[0][5] == "s" and phases[0][14] == "s"
    # Phase 2 (NS_LEFT): all 4 right turns are 's'
    for r_idx in (0, 5, 9, 14):
        assert phases[2][r_idx] == "s"
    # Phase 4 (EAST_ALL): E right turn 'G', N/S/W right turns 's'
    assert phases[4][5] == "G"
    for r_idx in (0, 9, 14):
        assert phases[4][r_idx] == "s"
    # Phase 6 (WEST_ALL): W right turn 'G', N/E/S right turns 's'
    assert phases[6][14] == "G"
    for r_idx in (0, 5, 9):
        assert phases[6][r_idx] == "s"


@pytest.mark.parametrize("scenario", CANONICAL_SCENARIOS)
def test_scenario_fleet_and_turn_ratios(scenario: str):
    """Verify 3-class fleet (80/15/5) and turn ratios (70/15/15) in canonical route files."""
    rou_file = os.path.join(PROJECT_ROOT, "scenarios", f"scenario_{scenario}.rou.xml")
    assert os.path.exists(rou_file), f"Missing scenario route file: {rou_file}"

    tree = ET.parse(rou_file)
    root = tree.getroot()

    vtype_counts: Counter[str] = Counter()
    turn_counts: Counter[str] = Counter()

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
        turn_counts[turn_map[edges]] += 1

    total = sum(vtype_counts.values())
    assert total > 5000, f"Expected >5000 vehicles in 3600s scenario '{scenario}', got {total}"

    moto_pct = vtype_counts["vType_motorcycle"] / total
    car_pct = vtype_counts["vType_car"] / total
    bus_pct = vtype_counts["vType_bus"] / total
    assert abs(moto_pct - 0.80) <= 0.02, f"{scenario} moto_pct={moto_pct:.4f}"
    assert abs(car_pct - 0.15) <= 0.02, f"{scenario} car_pct={car_pct:.4f}"
    assert abs(bus_pct - 0.05) <= 0.02, f"{scenario} bus_pct={bus_pct:.4f}"

    straight_pct = turn_counts["straight"] / total
    right_pct = turn_counts["right"] / total
    left_pct = turn_counts["left"] / total
    assert abs(straight_pct - 0.70) <= 0.02, f"{scenario} straight_pct={straight_pct:.4f}"
    assert abs(right_pct - 0.15) <= 0.02, f"{scenario} right_pct={right_pct:.4f}"
    assert abs(left_pct - 0.15) <= 0.02, f"{scenario} left_pct={left_pct:.4f}"


def test_rtor_proceeds_when_clear_and_yields_when_blocked():
    """Verify RTOR 's' allows right turn on red when clear and yields when blocked."""
    with tempfile.TemporaryDirectory() as td:
        rou_file = os.path.join(td, "rtor_test.rou.xml")
        with open(rou_file, "w", encoding="utf-8") as f:
            f.write(
                """<routes>
    <route id="r_E_R" edges="E2J0 J02N"/>
    <route id="r_E_S" edges="E2J0 J02W"/>
    <vehicle id="rtor_clear" type="vType_car" route="r_E_R" depart="0" departLane="0" departPos="360" departSpeed="max"/>
    <vehicle id="blocker_s" type="vType_car" route="r_E_S" depart="20" departLane="0" departPos="385" departSpeed="0"/>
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
            # Keep Phase 0 (NS_STRAIGHT) active: East-West is RED with 's' on link 5
            conn.trafficlight.setPhase("J0", 0)
            clear_entered_j02n = False
            blocked_waiting_at_35 = False

            for t in range(45):
                conn.simulationStep()
                active_ids = conn.vehicle.getIDList()
                if "rtor_clear" in active_ids and conn.vehicle.getRoadID("rtor_clear") == "J02N":
                    clear_entered_j02n = True
                if t == 35 and "rtor_blocked" in active_ids:
                    blocked_waiting_at_35 = (
                        conn.vehicle.getRoadID("rtor_blocked") == "E2J0"
                        and conn.vehicle.getSpeed("rtor_blocked") < 0.2
                    )

            assert clear_entered_j02n, "Right-turning vehicle failed to proceed on red ('s') when clear"
            assert blocked_waiting_at_35, "Right-turning vehicle failed to yield behind straight vehicle on red"
        finally:
            conn.close()


def test_phase1_300s_smoke_and_multi_scenario():
    """Verify 300s simulation on 5x2 network with 0 collisions/teleports and 36D obs."""
    env = SumoIntersectionEnv(
        net_file="net/intersection.net.xml",
        route_file="scenarios/scenario_normal.rou.xml",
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
        assert env.action_space.n == 4
        assert env.observation_space.shape == (36,)

        obs, info = env.reset(seed=42)
        assert obs.shape == (36,)
        assert np.all(obs >= 0.0) and np.all(obs <= 1.0)

        action_sequence = [0, 1, 2, 3]
        while env.sim_step < 300:
            current_action = action_sequence[(env.sim_step // 40) % 4]
            obs, _reward, terminated, truncated, info = env.step(current_action)
            assert obs.shape == (36,)
            assert np.all(obs >= 0.0) and np.all(obs <= 1.0)
            assert info["collisions"] == 0, f"Collision at t={info['step_time']}"
            assert info["teleports"] == 0, f"Teleport at t={info['step_time']}"
            assert len(info["lane_queues_pcu"]) == 14
            assert len(info["outflow_lane_pcu"]) == 14
            assert "active_buses" in info
            assert info["total_queue_m"] >= 0.0
            if terminated or truncated:
                break

        for sc in ["peak", "asym", "dynamic_wave"]:
            obs_sc, info_sc = env.reset(options={"scenario": sc})
            assert obs_sc.shape == (36,)
            for _ in range(3):
                obs_sc, _, _, _, info_sc = env.step(0)
                assert info_sc["collisions"] == 0
                assert info_sc["teleports"] == 0
    finally:
        env.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
