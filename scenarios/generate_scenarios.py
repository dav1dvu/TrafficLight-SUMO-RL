"""Traffic Flow Scenario Generator for 4-Way Mixed Traffic Intersection in SUMO.
Asymmetric geometry: Major Arterial (North-South, 4x4) and Minor Collector (East-West, 2x2).
Complies with python-pro and architecture-patterns standards.

Generates 5 realistic traffic scenarios:
  1. scenario_low.rou.xml      (~600 veh/h, low flow, NS:EW = 2:1)
  2. scenario_medium.rou.xml   (~1400 veh/h, balanced arterial, NS:EW = 2:1)
  3. scenario_peak.rou.xml     (~2400 veh/h, congested overload, NS:EW = 2:1)
  4. scenario_asym.rou.xml     (Heavy Asymmetric Rush Hour: NS 80% = 1600 veh/h, EW 20% = 400 veh/h)
  5. scenario_burst.rou.xml    (Periodic shockwaves: baseline 800 veh/h with 3000 veh/h bursts, NS:EW = 2:1)

Turn distribution:
  - North-South (Major Arterial): 55% Straight, 30% Right, 15% Left
  - East-West (Minor Collector):  35% Straight, 35% Right, 30% Left

Vehicle fleet ratio:
  - 70% Motorcycle (vType_motorcycle)
  - 30% Passenger Car (vType_car)
"""

from __future__ import annotations

import os
import random
import xml.etree.ElementTree as ET
from typing import Callable, Dict, List, Optional, Tuple

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCENARIO_SEED_OFFSETS: Dict[str, int] = {
    "low": 0,
    "medium": 1,
    "peak": 2,
    "asym": 3,
    "burst": 4,
}

SCENARIO_RATES: Dict[str, Dict[str, float]] = {
    "low": {"N": 200, "S": 200, "E": 100, "W": 100},
    "medium": {"N": 467, "S": 467, "E": 233, "W": 233},
    "peak": {"N": 800, "S": 800, "E": 400, "W": 400},
    "asym": {"N": 800, "S": 800, "E": 200, "W": 200},
    "burst": {"N": 267, "S": 267, "E": 133, "W": 133},
}


def burst_rate_fn(t: float, direction: str, base: float) -> float:
    """Periodic shockwave surge up to 3,000 veh/h with 2:1 NS:EW ratio."""
    phase = t % 600.0
    if (150.0 <= phase < 250.0) or (450.0 <= phase < 550.0):
        return 1000.0 if direction in ("N", "S") else 500.0
    return base


ROUTES: Dict[str, Dict[str, str]] = {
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
    """Sample a turn route based on origin approach.

    - North-South (Arterial): 55% Straight, 30% Right, 15% Left.
    - East-West (Collector):  35% Straight, 35% Right, 30% Left.
    """
    r = rng.random()
    if origin in ("N", "S"):
        # North-South: 55% Straight, 30% Right, 15% Left
        if r < 0.55:
            return ROUTES[origin]["straight"]
        elif r < 0.85:
            return ROUTES[origin]["right"]
        else:
            return ROUTES[origin]["left"]
    else:
        # East-West: 35% Straight, 35% Right, 30% Left
        if r < 0.35:
            return ROUTES[origin]["straight"]
        elif r < 0.70:
            return ROUTES[origin]["right"]
        else:
            return ROUTES[origin]["left"]


def sample_vtype(rng: random.Random) -> str:
    """Sample vehicle type: 70% motorcycle, 30% car."""
    return "vType_motorcycle" if rng.random() < 0.70 else "vType_car"


def generate_scenario_vehicles(
    rates_by_direction: Dict[str, float],
    duration: float = 3600.0,
    seed: int = 42,
    time_varying_fn: Optional[Callable[[float, str, float], float]] = None,
) -> List[Dict]:
    """Generate vehicles using a Poisson arrival process with minimal headway.

    Args:
        rates_by_direction: Dict of {direction: veh_per_hour}
        duration: simulation duration in seconds (default 3600.0)
        seed: random seed for reproducibility
        time_varying_fn: optional function fn(t, direction, base_rate) -> rate
    """
    rng = random.Random(seed)
    vehicles = []
    veh_counter = 0

    for direction, base_rate in rates_by_direction.items():
        t = 0.0
        while t < duration:
            rate = base_rate
            if time_varying_fn is not None:
                rate = time_varying_fn(t, direction, base_rate)

            lambda_sec = rate / 3600.0
            if lambda_sec <= 0:
                t += 1.0
                continue

            # Exponential inter-arrival time
            dt = rng.expovariate(lambda_sec)
            # Ensure safe minimal headway
            dt = max(dt, 0.6)
            t += dt

            if t < duration:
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

    # Sort all vehicles globally by depart time
    vehicles.sort(key=lambda v: v["depart"])
    return vehicles


def write_rou_file(filepath: str, vehicles: List[Dict]):
    """Write vehicles to a SUMO .rou.xml file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">\n')
        f.write(ROUTE_DEFINITIONS)
        f.write("\n")

        for v in vehicles:
            f.write(
                f'    <vehicle id="{v["id"]}" type="{v["type"]}" route="{v["route"]}" '
                f'depart="{v["depart"]:.2f}" departLane="best" departSpeed="max" departPos="base"/>\n'
            )

        f.write("</routes>\n")


def summarize_vehicles(scenario_name: str, vehicles: List[Dict]):
    """Print statistical breakdown of generated vehicles."""
    total = len(vehicles)
    if total == 0:
        print(f"=== {scenario_name} ===: 0 vehicles generated.")
        return

    motos = sum(1 for v in vehicles if v["type"] == "vType_motorcycle")
    cars = sum(1 for v in vehicles if v["type"] == "vType_car")

    ns_count = sum(1 for v in vehicles if v["origin"] in ("N", "S"))
    ew_count = sum(1 for v in vehicles if v["origin"] in ("E", "W"))

    # Breakdown by axis
    ns_straight = sum(1 for v in vehicles if v["origin"] in ("N", "S") and v["route"] in ("route_N_S", "route_S_N"))
    ns_right = sum(1 for v in vehicles if v["origin"] in ("N", "S") and v["route"] in ("route_N_W", "route_S_E"))
    ns_left = sum(1 for v in vehicles if v["origin"] in ("N", "S") and v["route"] in ("route_N_E", "route_S_W"))

    ew_straight = sum(1 for v in vehicles if v["origin"] in ("E", "W") and v["route"] in ("route_E_W", "route_W_E"))
    ew_right = sum(1 for v in vehicles if v["origin"] in ("E", "W") and v["route"] in ("route_E_N", "route_W_S"))
    ew_left = sum(1 for v in vehicles if v["origin"] in ("E", "W") and v["route"] in ("route_E_S", "route_W_N"))

    print(f"=== {scenario_name} ===")
    print(f"  Total vehicles: {total} veh/h")
    print(f"  Fleet: Motorcycles={motos} ({motos / total * 100:.1f}%), Cars={cars} ({cars / total * 100:.1f}%)")
    print(f"  Flow Ratio: NS={ns_count} ({ns_count / total * 100:.1f}%), EW={ew_count} ({ew_count / total * 100:.1f}%) [Ratio NS:EW = {ns_count / max(ew_count, 1):.2f}:1]")
    print(f"  NS Turns ({ns_count} veh): Straight={ns_straight} ({ns_straight / max(ns_count, 1) * 100:.1f}%), Right={ns_right} ({ns_right / max(ns_count, 1) * 100:.1f}%), Left={ns_left} ({ns_left / max(ns_count, 1) * 100:.1f}%)")
    print(f"  EW Turns ({ew_count} veh): Straight={ew_straight} ({ew_straight / max(ew_count, 1) * 100:.1f}%), Right={ew_right} ({ew_right / max(ew_count, 1) * 100:.1f}%), Left={ew_left} ({ew_left / max(ew_count, 1) * 100:.1f}%)\n")


def ensure_scenario_route_file(
    scenario: str,
    seed: int = 42,
    base_dir: Optional[str] = None,
    duration: float = 3600.0,
) -> str:
    """Return canonical route file for seed=42 or deterministic seed variant for seed!=42."""
    if scenario not in SCENARIO_RATES:
        raise ValueError(f"Unknown scenario '{scenario}'. Expected one of {list(SCENARIO_RATES)}")

    scenarios_dir = base_dir if base_dir is not None else os.path.join(PROJECT_DIR, "scenarios")
    if int(seed) == 42:
        canonical = os.path.join(scenarios_dir, f"scenario_{scenario}.rou.xml")
        if os.path.exists(canonical):
            return canonical

    variant_dir = os.path.join(scenarios_dir, "seed_variants")
    variant_path = os.path.join(variant_dir, f"scenario_{scenario}_seed{int(seed)}.rou.xml")
    if os.path.exists(variant_path):
        return variant_path

    time_fn = burst_rate_fn if scenario == "burst" else None
    effective_seed = int(seed) + SCENARIO_SEED_OFFSETS[scenario]
    vehicles = generate_scenario_vehicles(
        SCENARIO_RATES[scenario],
        duration=duration,
        seed=effective_seed,
        time_varying_fn=time_fn,
    )
    write_rou_file(variant_path, vehicles)
    return variant_path


def count_scenario_demand(route_file: str, sim_max_time: float = 1000.0) -> Tuple[int, float]:
    """Count vehicles scheduled to depart within [0, sim_max_time) and return (count, veh/h)."""
    root = ET.parse(route_file).getroot()
    veh_count = sum(
        1 for elem in root.findall("vehicle") if float(elem.get("depart", "0.0")) < float(sim_max_time)
    )
    demand_vph = (float(veh_count) / max(float(sim_max_time), 1.0)) * 3600.0
    return veh_count, demand_vph


def generate_all_scenarios(base_dir: str = "scenarios", seed: int = 42):
    """Generate all 5 standard scenarios for benchmarking.

    Total flow ratio: Major Arterial (NS) : Minor Collector (EW) = 2 : 1.
    """
    # 1. Low Flow (~600 veh/h, NS:EW = 2:1 -> NS=400 (200 each), EW=200 (100 each))
    v_low = generate_scenario_vehicles(SCENARIO_RATES["low"], seed=seed)
    f_low = os.path.join(base_dir, "scenario_low.rou.xml")
    write_rou_file(f_low, v_low)
    summarize_vehicles("Scenario 1: Low Flow (~600 veh/h, NS:EW=2:1)", v_low)

    # 2. Medium Flow (~1400 veh/h, NS:EW = 2:1 -> NS=934 (467 each), EW=466 (233 each))
    v_med = generate_scenario_vehicles(SCENARIO_RATES["medium"], seed=seed + 1)
    f_med = os.path.join(base_dir, "scenario_medium.rou.xml")
    write_rou_file(f_med, v_med)
    summarize_vehicles("Scenario 2: Medium Balanced (~1400 veh/h, NS:EW=2:1)", v_med)

    # 3. Peak Flow (~2400 veh/h, NS:EW = 2:1 -> NS=1600 (800 each), EW=800 (400 each))
    v_peak = generate_scenario_vehicles(SCENARIO_RATES["peak"], seed=seed + 2)
    f_peak = os.path.join(base_dir, "scenario_peak.rou.xml")
    write_rou_file(f_peak, v_peak)
    summarize_vehicles("Scenario 3: Peak Congested (~2400 veh/h, NS:EW=2:1)", v_peak)

    # 4. Asymmetric Rush Hour Flow (North-South 80% = 1600 veh/h, East-West 20% = 400 veh/h)
    v_asym = generate_scenario_vehicles(SCENARIO_RATES["asym"], seed=seed + 3)
    f_asym = os.path.join(base_dir, "scenario_asym.rou.xml")
    write_rou_file(f_asym, v_asym)
    summarize_vehicles("Scenario 4: Asymmetric Rush Hour (NS 80% / EW 20%)", v_asym)

    # 5. Burst Wave Flow (Baseline 800 veh/h with bursts up to 3000 veh/h, NS:EW = 2:1)
    v_burst = generate_scenario_vehicles(
        SCENARIO_RATES["burst"], seed=seed + 4, time_varying_fn=burst_rate_fn
    )
    f_burst = os.path.join(base_dir, "scenario_burst.rou.xml")
    write_rou_file(f_burst, v_burst)
    summarize_vehicles("Scenario 5: Wave Burst (Shockwaves up to 3000 veh/h, NS:EW=2:1)", v_burst)


if __name__ == "__main__":
    generate_all_scenarios()
