"""Traffic Flow Scenario Generator for 4-Way Mixed Traffic Intersection in SUMO.
Complies with python-pro and architecture-patterns standards.

Generates 5 realistic traffic scenarios:
  1. scenario_low.rou.xml      (~600 veh/h, low flow)
  2. scenario_medium.rou.xml   (~1400 veh/h, balanced medium)
  3. scenario_peak.rou.xml     (~2400 veh/h, congested overload)
  4. scenario_asym.rou.xml     (Asymmetric: North-South 80% = 1600 veh/h, East-West 20% = 400 veh/h)
  5. scenario_burst.rou.xml    (Periodic shockwaves: baseline 800 veh/h with 3000 veh/h bursts)

Turn distribution matches ref/intersection.gaml:
  - 40% Straight
  - 40% Right turn
  - 20% Left turn

Vehicle fleet ratio matches ref/intersection.gaml:
  - 70% Motorcycle (vType_motorcycle)
  - 30% Passenger Car (vType_car)
"""

import os
import random
from typing import Dict, List, Tuple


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
    """Sample a route for a given origin approach based on 40/40/20 turn distribution."""
    r = rng.random()
    if r < 0.40:
        return ROUTES[origin]["straight"]
    elif r < 0.80:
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
    time_varying_fn=None,
) -> List[Dict]:
    """Generate vehicles using a Poisson arrival process with min headway.

    Args:
        rates_by_direction: Dict of {direction: veh_per_hour}
        duration: simulation duration in seconds (default 3600)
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
    motos = sum(1 for v in vehicles if v["type"] == "vType_motorcycle")
    cars = sum(1 for v in vehicles if v["type"] == "vType_car")
    straight = sum(1 for v in vehicles if v["route"].endswith(("_S", "_N", "_W", "_E")) and not v["route"].endswith(("_W_S", "_E_N", "_N_W", "_S_E", "_N_E", "_S_W", "_E_S", "_W_N")))
    # Precise turn counts:
    straight_cnt = sum(1 for v in vehicles if v["route"] in ("route_N_S", "route_S_N", "route_E_W", "route_W_E"))
    right_cnt = sum(1 for v in vehicles if v["route"] in ("route_N_W", "route_S_E", "route_E_N", "route_W_S"))
    left_cnt = sum(1 for v in vehicles if v["route"] in ("route_N_E", "route_S_W", "route_E_S", "route_W_N"))

    ns_count = sum(1 for v in vehicles if v["origin"] in ("N", "S"))
    ew_count = sum(1 for v in vehicles if v["origin"] in ("E", "W"))

    print(f"=== {scenario_name} ===")
    print(f"  Total vehicles: {total} veh/h")
    print(f"  Motorcycles: {motos} ({motos / total * 100:.1f}%), Cars: {cars} ({cars / total * 100:.1f}%)")
    print(f"  Turns: Straight={straight_cnt} ({straight_cnt / total * 100:.1f}%), Right={right_cnt} ({right_cnt / total * 100:.1f}%), Left={left_cnt} ({left_cnt / total * 100:.1f}%)")
    print(f"  Approaches: NS={ns_count} ({ns_count / total * 100:.1f}%), EW={ew_count} ({ew_count / total * 100:.1f}%)\n")


def generate_all_scenarios(base_dir: str = "scenarios", seed: int = 42):
    """Generate all 5 standard scenarios for benchmarking."""
    # 1. Low Flow (~600 veh/h balanced: 150 each)
    low_rates = {"N": 150, "S": 150, "E": 150, "W": 150}
    v_low = generate_scenario_vehicles(low_rates, seed=seed)
    f_low = os.path.join(base_dir, "scenario_low.rou.xml")
    write_rou_file(f_low, v_low)
    summarize_vehicles("Scenario 1: Low Flow (~600 veh/h)", v_low)

    # 2. Medium Flow (~1400 veh/h balanced: 350 each)
    med_rates = {"N": 350, "S": 350, "E": 350, "W": 350}
    v_med = generate_scenario_vehicles(med_rates, seed=seed + 1)
    f_med = os.path.join(base_dir, "scenario_medium.rou.xml")
    write_rou_file(f_med, v_med)
    summarize_vehicles("Scenario 2: Medium Balanced (~1400 veh/h)", v_med)

    # 3. Peak Flow (~2400 veh/h congested: 600 each)
    peak_rates = {"N": 600, "S": 600, "E": 600, "W": 600}
    v_peak = generate_scenario_vehicles(peak_rates, seed=seed + 2)
    f_peak = os.path.join(base_dir, "scenario_peak.rou.xml")
    write_rou_file(f_peak, v_peak)
    summarize_vehicles("Scenario 3: Peak Congested (~2400 veh/h)", v_peak)

    # 4. Asymmetric Flow (North-South 80% = 1600 veh/h, East-West 20% = 400 veh/h)
    asym_rates = {"N": 800, "S": 800, "E": 200, "W": 200}
    v_asym = generate_scenario_vehicles(asym_rates, seed=seed + 3)
    f_asym = os.path.join(base_dir, "scenario_asym.rou.xml")
    write_rou_file(f_asym, v_asym)
    summarize_vehicles("Scenario 4: Asymmetric Rush Hour (NS 80% / EW 20%)", v_asym)

    # 5. Burst Wave Flow (Baseline 800 veh/h with bursts up to 3000 veh/h)
    # Cycles of 600 seconds:
    # 0..150s: baseline (200 veh/h/dir = 800 veh/h total)
    # 150..250s: shockwave burst (750 veh/h/dir = 3000 veh/h total)
    # 250..450s: baseline
    # 450..550s: shockwave burst
    # 550..600s: baseline
    def burst_fn(t: float, direction: str, base: float) -> float:
        phase = t % 600.0
        if (150.0 <= phase < 250.0) or (450.0 <= phase < 550.0):
            # Surge to 750 veh/h per direction = 3000 veh/h total
            return 750.0
        return 200.0

    burst_rates = {"N": 200, "S": 200, "E": 200, "W": 200}
    v_burst = generate_scenario_vehicles(burst_rates, seed=seed + 4, time_varying_fn=burst_fn)
    f_burst = os.path.join(base_dir, "scenario_burst.rou.xml")
    write_rou_file(f_burst, v_burst)
    summarize_vehicles("Scenario 5: Wave Burst (Shockwaves up to 3000 veh/h)", v_burst)


if __name__ == "__main__":
    generate_all_scenarios()
