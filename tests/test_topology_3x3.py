"""Validation Suite for Base 3x3 RTOR Mixed Traffic SUMO Intersection (Chapter 3).

Verifies:
  1. 3x3 Network topology: 12 incoming/outgoing lanes, 12 signal links, RTOR 's' at [0, 3, 6, 9],
     and both 8-phase programs (`split_4phase` and `symmetric_4phase`) of length 12.
  2. 3x3 Scenarios (`normal` ~6,000 veh/h, `peak` ~11,100 veh/h): 70/25/5 fleet,
     50/50 N-S/E-W axis split, 60/20/20 turn proportions.
  3. 3x3 SumoIntersectionEnv 150s smoke run with 0 collisions/teleports and obs.shape == (32,).
"""

from __future__ import annotations

import os
import random
import sys
import xml.etree.ElementTree as ET
from collections import Counter

import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from controllers.fixed_time import FixedTimeController
from controllers.max_pressure import MaxPressureController
from env.sumo_env import SumoIntersectionEnv
from scenarios.generate_scenarios import SCENARIO_SEED_OFFSETS, sample_fleet_mix

NET_3X3 = os.path.join(PROJECT_ROOT, "net", "3x3", "intersection_3x3.net.xml")


def test_3x3_network_topology_and_signal_links():
    """Verify 3x3 geometry: 12 lanes in/out, 12 links, RTOR 's' at [0, 3, 6, 9], len=12 phases."""
    assert os.path.exists(NET_3X3), f"Missing 3x3 network file: {NET_3X3}"
    tree = ET.parse(NET_3X3)
    root = tree.getroot()

    edge_lanes = {}
    for edge in root.findall("edge"):
        eid = edge.get("id", "")
        if not eid.startswith(":"):
            lanes = edge.findall("lane")
            edge_lanes[eid] = len(lanes)
            for lane in lanes:
                assert float(lane.get("width", "0")) == pytest.approx(3.75, abs=1e-3)
    for eid in ("N2J0", "S2J0", "E2J0", "W2J0", "J02N", "J02S", "J02E", "J02W"):
        assert edge_lanes.get(eid) == 3, f"{eid} expected 3 lanes, got {edge_lanes.get(eid)}"

    tls_conns = []
    for conn in root.findall("connection"):
        if conn.get("tl") == "J0":
            tls_conns.append((
                int(conn.get("linkIndex", -1)),
                conn.get("from", ""),
                conn.get("fromLane", ""),
                conn.get("dir", ""),
            ))
    tls_conns.sort(key=lambda x: x[0])
    assert len(tls_conns) == 12
    assert [c[0] for c in tls_conns] == list(range(12))
    assert [c[0] for c in tls_conns if c[3] == "r"] == [0, 3, 6, 9]

    programs = {
        tl.get("programID", ""): [p.get("state", "") for p in tl.findall("phase")]
        for tl in root.findall("tlLogic")
        if tl.get("id") == "J0"
    }
    assert {"split_4phase", "symmetric_4phase"}.issubset(programs.keys())
    for prog_id in ("split_4phase", "symmetric_4phase"):
        assert len(programs[prog_id]) == 8
        for st in programs[prog_id]:
            assert len(st) == 12


@pytest.mark.parametrize("scenario,expected_total,tol", [("normal", 6000, 250), ("peak", 11100, 400)])
def test_3x3_scenarios_fleet_and_turn_ratios(scenario: str, expected_total: int, tol: int):
    """Verify 3x3 scenarios: 50/50 BN-DT, 60/20/20 turns, 70/25/5 fleet."""
    rou_file = os.path.join(PROJECT_ROOT, "scenarios", "3x3", f"scenario_{scenario}.rou.xml")
    assert os.path.exists(rou_file), f"Missing 3x3 route file: {rou_file}"

    root = ET.parse(rou_file).getroot()
    route_defs = {r.get("id", ""): tuple(r.get("edges", "").split()) for r in root.findall("route")}
    turn_map = {
        ("N2J0", "J02S"): ("NS", "straight"), ("N2J0", "J02W"): ("NS", "right"), ("N2J0", "J02E"): ("NS", "left"),
        ("S2J0", "J02N"): ("NS", "straight"), ("S2J0", "J02E"): ("NS", "right"), ("S2J0", "J02W"): ("NS", "left"),
        ("E2J0", "J02W"): ("EW", "straight"), ("E2J0", "J02N"): ("EW", "right"), ("E2J0", "J02S"): ("EW", "left"),
        ("W2J0", "J02E"): ("EW", "straight"), ("W2J0", "J02S"): ("EW", "right"), ("W2J0", "J02N"): ("EW", "left"),
    }

    vtypes: Counter[str] = Counter()
    axes: Counter[str] = Counter()
    turns: Counter[str] = Counter()
    for veh in root.findall("vehicle"):
        vtypes[veh.get("type", "")] += 1
        axis, turn = turn_map[route_defs[veh.get("route", "")]]
        axes[axis] += 1
        turns[turn] += 1

    total = sum(vtypes.values())
    assert abs(total - expected_total) <= tol
    assert abs((axes["NS"] / total) - 0.50) <= 0.025
    assert abs((turns["straight"] / total) - 0.60) <= 0.025
    assert abs((turns["right"] / total) - 0.20) <= 0.025
    assert abs((turns["left"] / total) - 0.20) <= 0.025
    target_moto, target_car, target_bus = sample_fleet_mix(
        random.Random(42 + SCENARIO_SEED_OFFSETS[scenario])
    )
    assert 0.65 <= target_moto <= 0.75
    assert 0.20 <= target_car <= 0.30
    assert 0.01 <= target_bus <= 0.10
    assert abs((vtypes["vType_motorcycle"] / total) - target_moto) <= 0.02
    assert abs((vtypes["vType_car"] / total) - target_car) <= 0.02
    assert abs((vtypes["vType_bus"] / total) - target_bus) <= 0.02


@pytest.mark.parametrize("signal_mode", ["split", "symmetric"])
def test_3x3_env_150s_smoke_zero_collisions_and_teleports(signal_mode: str):
    """Run 150s simulation on 3x3 SumoIntersectionEnv and verify 32D obs & safety."""
    env = SumoIntersectionEnv(
        topology="3x3",
        use_gui=False,
        use_libsumo=True,
        sim_max_time=150,
        seed=42,
        signal_mode=signal_mode,
    )
    ft = FixedTimeController(topology="3x3", signal_mode=signal_mode, traffic_regime="normal")
    mp = MaxPressureController(topology="3x3", signal_mode=signal_mode)
    assert len(mp.phase_incoming_lanes[0]) == 2
    try:
        obs, info = env.reset(seed=42)
        ft.reset()
        assert obs.shape == (32,)
        assert len(env.INCOMING_LANES) == 12
        assert len(env.CONTROLLED_INCOMING_LANES) == 8
        done = False
        while not done:
            action = ft.act(obs, info)
            obs, _rew, term, trunc, info = env.step(action)
            done = term or trunc
            assert obs.shape == (32,)
            assert np.all(obs >= 0.0) and np.all(obs <= 1.0)
            assert info["collisions"] == 0
            assert info["teleports"] == 0
    finally:
        env.close()
