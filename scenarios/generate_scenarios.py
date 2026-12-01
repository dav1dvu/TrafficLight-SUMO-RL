"""Traffic Flow Scenario Generator for 4-Way Mixed Traffic Intersection in SUMO.
5x3 dedicated-lane geometry: Major Arterial (North-South, 5x5) and Minor Collector (East-West, 3x3).
Simulates 3,600s with 3-class mixed fleet (70% motorcycle, 25% car, 5% bus).
Turn proportions: N/S = 70% straight / 15% right / 15% left; E/W = 15% straight / 20% right / 65% left.

Generates 4 realistic traffic scenarios:
  1. scenario_normal.rou.xml       (8,000 veh/h, 60% NS / 40% EW)
  2. scenario_peak.rou.xml         (14,800 veh/h, 60% NS / 40% EW)
  3. scenario_asym.rou.xml         (12,000 veh/h, 55% NS / 45% EW)
  4. scenario_dynamic_wave.rou.xml (4 x 900s segments: 8,000 -> 14,800 -> 12,000 -> 6,400 veh/h)
"""

from __future__ import annotations

import os
import random
import xml.etree.ElementTree as ET
from collections.abc import Callable

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCENARIO_SEED_OFFSETS: dict[str, int] = {
    "normal": 0,
    "peak": 1,
    "asym": 2,
    "dynamic_wave": 3,
}

# Standard scenarios (normal, peak, and dynamic_wave base/off-peak/peak segments)
# use a 60% N-S / 40% E-W axis split matching the 5x3 arterial-vs-collector geometry.
# Intentionally, `asym` (and dynamic_wave segment 3) keeps 55% N-S / 45% E-W as a
# heavier-cross-street control scenario to stress-test E-W left-turn pressure.
SCENARIO_RATES: dict[str, dict[str, float]] = {
    "normal": {"N": 2400.0, "S": 2400.0, "E": 1600.0, "W": 1600.0},       # 8,000 veh/h (60/40)
    "peak": {"N": 4440.0, "S": 4440.0, "E": 2960.0, "W": 2960.0},         # 14,800 veh/h (60/40)
    "asym": {"N": 3300.0, "S": 3300.0, "E": 2700.0, "W": 2700.0},         # 12,000 veh/h (55/45 control)
    "dynamic_wave": {"N": 2400.0, "S": 2400.0, "E": 1600.0, "W": 1600.0}, # base 8,000 veh/h (60/40)
}

DYNAMIC_WAVE_SEGMENTS: list[tuple[float, float, dict[str, float]]] = [
    (0.0, 900.0, {"N": 2400.0, "S": 2400.0, "E": 1600.0, "W": 1600.0}),     # 8,000 veh/h (60/40)
    (900.0, 1800.0, {"N": 4440.0, "S": 4440.0, "E": 2960.0, "W": 2960.0}),  # 14,800 veh/h (60/40)
    (1800.0, 2700.0, {"N": 3300.0, "S": 3300.0, "E": 2700.0, "W": 2700.0}), # 12,000 veh/h (55/45 control)
    (2700.0, 3600.0, {"N": 1920.0, "S": 1920.0, "E": 1280.0, "W": 1280.0}), # 6,400 veh/h (60/40)
]


def dynamic_wave_rate_fn(t: float, direction: str, base: float = 0.0) -> float:
    """Return hourly arrival rate for dynamic_wave across four 900s segments."""
    for seg_start, seg_end, rates in DYNAMIC_WAVE_SEGMENTS:
        if seg_start <= t < seg_end:
            return rates[direction]
    return base


ROUTES: dict[str, dict[str, str]] = {
    "N": {
        "straight": "route_N_S",
        "right": "route_N_W",
        "left": "route_N_E",
    },
    "S": {
        "straight": "route_S_N",
        "right": "route_S_E",
        "left": "route_S_W",
    },
    "E": {
        "straight": "route_E_W",
        "right": "route_E_N",
        "left": "route_E_S",
    },
    "W": {
        "straight": "route_W_E",
        "right": "route_W_S",
        "left": "route_W_N",
    },
}

ROUTE_DEFINITIONS = """    <!-- Routes for North approach -->
    <route id="route_N_S" edges="N2J0 J02S"/>
    <route id="route_N_W" edges="N2J0 J02W"/>
    <route id="route_N_E" edges="N2J0 J02E"/>

    <!-- Routes for South approach -->
    <route id="route_S_N" edges="S2J0 J02N"/>
    <route id="route_S_E" edges="S2J0 J02E"/>
    <route id="route_S_W" edges="S2J0 J02W"/>

    <!-- Routes for East approach -->
    <route id="route_E_W" edges="E2J0 J02W"/>
    <route id="route_E_N" edges="E2J0 J02N"/>
    <route id="route_E_S" edges="E2J0 J02S"/>

    <!-- Routes for West approach -->
    <route id="route_W_E" edges="W2J0 J02E"/>
    <route id="route_W_S" edges="W2J0 J02S"/>
    <route id="route_W_N" edges="W2J0 J02N"/>
"""


def sample_turn_route(origin: str, rng: random.Random) -> str:
    """Sample a turn route by approach axis:
    N/S: 70% straight, 15% right, 15% left.
    E/W: 15% straight, 20% right, 65% left.
    """
    r = rng.random()
    if origin in ("N", "S"):
        if r < 0.70:
            return ROUTES[origin]["straight"]
        if r < 0.85:
            return ROUTES[origin]["right"]
        return ROUTES[origin]["left"]
    if r < 0.15:
        return ROUTES[origin]["straight"]
    if r < 0.35:
        return ROUTES[origin]["right"]
    return ROUTES[origin]["left"]


def sample_vtype(rng: random.Random) -> str:
    """Sample vehicle type: 70% motorcycle, 25% car, 5% bus."""
    r = rng.random()
    if r < 0.70:
        return "vType_motorcycle"
    if r < 0.95:
        return "vType_car"
    return "vType_bus"


def generate_scenario_vehicles(
    rates_by_direction: dict[str, float],
    duration: float = 3600.0,
    seed: int = 42,
    time_varying_fn: Callable[[float, str, float], float] | None = None,
) -> list[dict]:
    """Generate vehicles using a Poisson arrival process with dt >= 0.1s headway.

    When time_varying_fn is provided, sampling is bounded per 900s segment so
    inter-arrival jumps never overshoot segment boundaries.
    """
    rng = random.Random(seed)
    vehicles: list[dict] = []
    veh_counter = 0

    if time_varying_fn is not None:
        raw_segments = [(s, e) for s, e, _ in DYNAMIC_WAVE_SEGMENTS]
        segments = [(s, min(e, duration)) for s, e in raw_segments if s < duration]
    else:
        segments = [(0.0, duration)]

    for direction, base_rate in rates_by_direction.items():
        for seg_start, seg_end in segments:
            t = seg_start
            while t < seg_end:
                rate = time_varying_fn(t, direction, base_rate) if time_varying_fn is not None else base_rate
                lambda_sec = rate / 3600.0
                if lambda_sec <= 0.0:
                    t += 1.0
                    continue

                dt = max(rng.expovariate(lambda_sec), 0.1)
                t += dt

                if t < seg_end:
                    veh_counter += 1
                    vtype = sample_vtype(rng)
                    route = sample_turn_route(direction, rng)
                    vehicles.append(
                        {
                            "id": f"veh_{direction}_{veh_counter}",
                            "depart": round(t, 2),
                            "type": vtype,
                            "route": route,
                            "origin": direction,
                        }
                    )

    vehicles.sort(key=lambda v: v["depart"])
    return vehicles


def write_rou_file(filepath: str, vehicles: list[dict]) -> None:
    """Write vehicles to a SUMO .rou.xml file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">\n')
        f.write(ROUTE_DEFINITIONS)
        f.write("\n")

        f.writelines(f'    <vehicle id="{v["id"]}" type="{v["type"]}" route="{v["route"]}" '
                f'depart="{v["depart"]:.2f}" departLane="best" departSpeed="max" departPos="base"/>\n' for v in vehicles)

        f.write("</routes>\n")


def summarize_vehicles(scenario_name: str, vehicles: list[dict]) -> None:
    """Print statistical breakdown of generated vehicles."""
    total = len(vehicles)
    if total == 0:
        print(f"=== {scenario_name} ===: 0 vehicles generated.")
        return

    motos = sum(1 for v in vehicles if v["type"] == "vType_motorcycle")
    cars = sum(1 for v in vehicles if v["type"] == "vType_car")
    buses = sum(1 for v in vehicles if v["type"] == "vType_bus")

    ns_count = sum(1 for v in vehicles if v["origin"] in ("N", "S"))
    ew_count = sum(1 for v in vehicles if v["origin"] in ("E", "W"))

    straight_routes = {"route_N_S", "route_S_N", "route_E_W", "route_W_E"}
    right_routes = {"route_N_W", "route_S_E", "route_E_N", "route_W_S"}
    left_routes = {"route_N_E", "route_S_W", "route_E_S", "route_W_N"}

    n_straight = sum(1 for v in vehicles if v["route"] in straight_routes)
    n_right = sum(1 for v in vehicles if v["route"] in right_routes)
    n_left = sum(1 for v in vehicles if v["route"] in left_routes)

    print(f"=== {scenario_name} ===")
    print(f"  Total vehicles: {total} veh/h")
    print(
        f"  Fleet: Motorcycles={motos} ({motos / total * 100:.2f}%), "
        f"Cars={cars} ({cars / total * 100:.2f}%), "
        f"Buses={buses} ({buses / total * 100:.2f}%)"
    )
    print(
        f"  Axis Ratio: NS={ns_count} ({ns_count / total * 100:.2f}%), "
        f"EW={ew_count} ({ew_count / total * 100:.2f}%)"
    )
    print(
        f"  Turns: Straight={n_straight} ({n_straight / total * 100:.2f}%), "
        f"Right={n_right} ({n_right / total * 100:.2f}%), "
        f"Left={n_left} ({n_left / total * 100:.2f}%)\n"
    )


def ensure_scenario_route_file(
    scenario: str,
    seed: int = 42,
    base_dir: str | None = None,
    duration: float = 3600.0,
) -> str:
    """Return canonical route file for seed=42 or deterministic seed variant for seed!=42."""
    if scenario not in SCENARIO_RATES:
        raise ValueError(f"Unknown scenario '{scenario}'. Expected one of {list(SCENARIO_RATES)}")

    scenarios_dir = base_dir if base_dir is not None else os.path.join(PROJECT_DIR, "scenarios")
    time_fn = dynamic_wave_rate_fn if scenario == "dynamic_wave" else None
    effective_seed = int(seed) + SCENARIO_SEED_OFFSETS[scenario]

    if int(seed) == 42:
        canonical = os.path.join(scenarios_dir, f"scenario_{scenario}.rou.xml")
        if os.path.exists(canonical):
            return canonical
        vehicles = generate_scenario_vehicles(
            SCENARIO_RATES[scenario],
            duration=duration,
            seed=effective_seed,
            time_varying_fn=time_fn,
        )
        write_rou_file(canonical, vehicles)
        return canonical

    variant_dir = os.path.join(scenarios_dir, "seed_variants")
    variant_path = os.path.join(variant_dir, f"scenario_{scenario}_seed{int(seed)}.rou.xml")
    if os.path.exists(variant_path):
        return variant_path

    vehicles = generate_scenario_vehicles(
        SCENARIO_RATES[scenario],
        duration=duration,
        seed=effective_seed,
        time_varying_fn=time_fn,
    )
    write_rou_file(variant_path, vehicles)
    return variant_path


def count_scenario_demand(route_file: str, sim_max_time: float = 3600.0) -> tuple[int, float]:
    """Count vehicles scheduled to depart within [0, sim_max_time) and return (count, veh/h)."""
    root = ET.parse(route_file).getroot()
    veh_count = sum(
        1 for elem in root.findall("vehicle") if float(elem.get("depart", "0.0")) < float(sim_max_time)
    )
    demand_vph = (float(veh_count) / max(float(sim_max_time), 1.0)) * 3600.0
    return veh_count, demand_vph


def generate_all_scenarios(base_dir: str | None = None, seed: int = 42) -> None:
    """Generate all 4 canonical seed=42 scenarios for 3,600s benchmarking."""
    out_dir = base_dir if base_dir is not None else os.path.join(PROJECT_DIR, "scenarios")

    specs = [
        ("normal", "Scenario 1: Normal (8,000 veh/h, 60% NS / 40% EW)", None),
        ("peak", "Scenario 2: Peak (14,800 veh/h, 60% NS / 40% EW)", None),
        ("asym", "Scenario 3: Asymmetric (12,000 veh/h, 55% NS / 45% EW)", None),
        ("dynamic_wave", "Scenario 4: Dynamic Wave (4x900s: 8000->14800->12000->6400)", dynamic_wave_rate_fn),
    ]

    for name, label, time_fn in specs:
        eff_seed = seed + SCENARIO_SEED_OFFSETS[name]
        vehicles = generate_scenario_vehicles(
            SCENARIO_RATES[name],
            duration=3600.0,
            seed=eff_seed,
            time_varying_fn=time_fn,
        )
        filepath = os.path.join(out_dir, f"scenario_{name}.rou.xml")
        write_rou_file(filepath, vehicles)
        summarize_vehicles(label, vehicles)


if __name__ == "__main__":
    generate_all_scenarios()
