"""Traffic Flow Scenario Generator for 4-Way Mixed Traffic Intersections in SUMO.

Supports two topologies:
  1. `3x3` (Base Chapter 3 intersection, symmetric 50/50 BN-DT, 60% straight / 20% right / 20% left):
     - scenario_normal.rou.xml (6,000 veh/h) -> scenarios/3x3/
     - scenario_peak.rou.xml   (7,500 veh/h) -> scenarios/3x3/
  2. `5x3` (Transfer Chapter 4 arterial-collector, 60/40 BN-DT, N/S 60/20/20, E/W 20/20/60):
     - scenario_normal.rou.xml (8,000 veh/h) -> scenarios/5x3/
     - scenario_peak.rou.xml   (11,500 veh/h) -> scenarios/5x3/

Also supports generating multi-level demand sweep route files (`--fd-sweep`) for
Fundamental Diagram (k-v-q) analysis across 10 load levels per topology.
Simulates 3,600s with 3-class mixed fleet around nominal 70% motorcycle / 25% car / 5% bus
with per-scenario/seed perturbation of +-5 percentage points (bus floored at >= 1%, sum = 100%).
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import xml.etree.ElementTree as ET

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCENARIO_SEED_OFFSETS: dict[str, int] = {
    "normal": 0,
    "peak": 1,
}

TOPOLOGY_SCENARIOS: dict[str, dict[str, dict[str, float]]] = {
    "3x3": {
        "normal": {"N": 1500.0, "S": 1500.0, "E": 1500.0, "W": 1500.0},  # 6,000 veh/h (50/50)
        "peak": {"N": 1875.0, "S": 1875.0, "E": 1875.0, "W": 1875.0},    # 7,500 veh/h (50/50, near-saturation)
    },
    "5x3": {
        "normal": {"N": 2400.0, "S": 2400.0, "E": 1600.0, "W": 1600.0},  # 8,000 veh/h (60/40)
        "peak": {"N": 3450.0, "S": 3450.0, "E": 2300.0, "W": 2300.0},    # 11,500 veh/h (60/40, mild oversaturation)
    },
}

# Backward-compatible 5x3 alias
SCENARIO_RATES: dict[str, dict[str, float]] = TOPOLOGY_SCENARIOS["5x3"]

# Fundamental Diagram sweep levels (veh/h total across 4 approaches, low -> oversaturated)
FD_DEMAND_LEVELS: dict[str, list[int]] = {
    "3x3": [1500, 3000, 4500, 6000, 7500, 9000, 10500, 11500, 12500, 13500],
    "5x3": [2000, 4000, 6000, 8000, 10000, 11500, 13000, 14800, 16400, 18000],
}

TOPOLOGY_AXIS_SHARES: dict[str, dict[str, float]] = {
    "3x3": {"N": 0.25, "S": 0.25, "E": 0.25, "W": 0.25},  # 50/50 BN-DT
    "5x3": {"N": 0.30, "S": 0.30, "E": 0.20, "W": 0.20},  # 60/40 BN-DT
}

TOPOLOGY_TURN_PROBS: dict[str, dict[str, tuple[float, float, float]]] = {
    "3x3": {
        "NS": (0.60, 0.20, 0.20),
        "EW": (0.60, 0.20, 0.20),
    },
    "5x3": {
        "NS": (0.60, 0.20, 0.20),
        "EW": (0.20, 0.20, 0.60),
    },
}

# Nominal 3-class fleet mix and per-scenario/seed +-5 percentage-point bounds
BASE_FLEET_MIX: tuple[float, float, float] = (0.70, 0.25, 0.05)  # (motorcycle, car, bus)
FLEET_MIX_DELTA: float = 0.05
MIN_BUS_RATIO: float = 0.01
FLEET_MIX_BOUNDS: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
    (BASE_FLEET_MIX[0] - FLEET_MIX_DELTA, BASE_FLEET_MIX[0] + FLEET_MIX_DELTA),  # [0.65, 0.75]
    (BASE_FLEET_MIX[1] - FLEET_MIX_DELTA, BASE_FLEET_MIX[1] + FLEET_MIX_DELTA),  # [0.20, 0.30]
    (max(MIN_BUS_RATIO, BASE_FLEET_MIX[2] - FLEET_MIX_DELTA), BASE_FLEET_MIX[2] + FLEET_MIX_DELTA),  # [0.01, 0.10]
)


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


def _normalize_topology(topology: str) -> str:
    topo = topology.strip().lower()
    if topo not in TOPOLOGY_SCENARIOS:
        raise ValueError(f"Unsupported topology {topology!r}. Expected '3x3' or '5x3'.")
    return topo


def sample_turn_route(origin: str, rng: random.Random, topology: str = "5x3") -> str:
    """Sample a turn route by approach axis and topology turn ratios."""
    topo = _normalize_topology(topology)
    axis = "NS" if origin in ("N", "S") else "EW"
    p_straight, p_right, _p_left = TOPOLOGY_TURN_PROBS[topo][axis]
    r = rng.random()
    if r < p_straight:
        return ROUTES[origin]["straight"]
    if r < p_straight + p_right:
        return ROUTES[origin]["right"]
    return ROUTES[origin]["left"]


def sample_fleet_mix(rng: random.Random) -> tuple[float, float, float]:
    """Sample a per-scenario/seed fleet mix uniformly on the constrained +-5 pp simplex.

    Bounds (sum = 1.0 exactly):
      - motorcycle: [0.65, 0.75]
      - car:        [0.20, 0.30]
      - bus:        [0.01, 0.10] (floored at >= 1% so bus class is always represented)
    """
    (m_lo, m_hi), (c_lo, c_hi), (b_lo, b_hi) = FLEET_MIX_BOUNDS
    for _ in range(1000):
        p_moto = rng.uniform(m_lo, m_hi)
        p_car = rng.uniform(c_lo, c_hi)
        p_bus = 1.0 - p_moto - p_car
        if b_lo <= p_bus <= b_hi:
            return (p_moto, p_car, p_bus)

    # Analytic fallback guaranteed to satisfy all bounds and sum == 1.0
    p_moto = rng.uniform(m_lo, m_hi)
    rem = 1.0 - p_moto
    c_min = max(c_lo, rem - b_hi)
    c_max = min(c_hi, rem - b_lo)
    p_car = rng.uniform(c_min, c_max)
    p_bus = 1.0 - p_moto - p_car
    return (p_moto, p_car, p_bus)


def sample_vtype(
    rng: random.Random,
    fleet_mix: tuple[float, float, float] = BASE_FLEET_MIX,
) -> str:
    """Sample vehicle type from a (motorcycle, car, bus) probability triple."""
    p_moto, p_car, _p_bus = fleet_mix
    r = rng.random()
    if r < p_moto:
        return "vType_motorcycle"
    if r < p_moto + p_car:
        return "vType_car"
    return "vType_bus"


def generate_scenario_vehicles(
    rates_by_direction: dict[str, float],
    duration: float = 3600.0,
    seed: int = 42,
    topology: str = "5x3",
    fleet_mix: tuple[float, float, float] | None = None,
) -> list[dict]:
    """Generate vehicles using a Poisson arrival process with dt >= 0.1s headway.

    When `fleet_mix` is None, samples a deterministic per-scenario/seed fleet mix
    within +-5 percentage points of (70%, 25%, 5%) with bus >= 1% and sum = 100%.
    """
    topo = _normalize_topology(topology)
    rng = random.Random(seed)
    resolved_mix = sample_fleet_mix(rng) if fleet_mix is None else fleet_mix
    vehicles: list[dict] = []
    veh_counter = 0

    for direction, base_rate in rates_by_direction.items():
        t = 0.0
        while t < duration:
            lambda_sec = base_rate / 3600.0
            if lambda_sec <= 0.0:
                t += 1.0
                continue

            dt = max(rng.expovariate(lambda_sec), 0.1)
            t += dt

            if t < duration:
                veh_counter += 1
                vtype = sample_vtype(rng, fleet_mix=resolved_mix)
                route = sample_turn_route(direction, rng, topology=topo)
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


def write_rou_file(
    filepath: str,
    vehicles: list[dict],
    fleet_mix: tuple[float, float, float] | None = None,
) -> None:
    """Write vehicles to a SUMO .rou.xml file."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">\n')
        if fleet_mix is not None:
            f.write(
                f"    <!-- Target fleet mix (moto/car/bus): "
                f"{fleet_mix[0] * 100:.2f}% / {fleet_mix[1] * 100:.2f}% / {fleet_mix[2] * 100:.2f}% -->\n"
            )
        f.write(ROUTE_DEFINITIONS)
        f.write("\n")

        f.writelines(
            f'    <vehicle id="{v["id"]}" type="{v["type"]}" route="{v["route"]}" '
            f'depart="{v["depart"]:.2f}" departLane="best" departSpeed="max" departPos="base"/>\n'
            for v in vehicles
        )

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


def _topology_scenarios_dir(topology: str, base_dir: str | None = None) -> str:
    """Resolve scenario output folder per topology ('3x3' or '5x3')."""
    root_dir = base_dir if base_dir is not None else os.path.join(PROJECT_DIR, "scenarios")
    return os.path.join(root_dir, topology)


def ensure_scenario_route_file(
    scenario: str,
    seed: int = 42,
    base_dir: str | None = None,
    duration: float = 3600.0,
    topology: str = "5x3",
) -> str:
    """Return canonical route file for seed=42 or deterministic seed variant for seed!=42."""
    topo = _normalize_topology(topology)
    rates_map = TOPOLOGY_SCENARIOS[topo]
    if scenario not in rates_map:
        raise ValueError(f"Unknown scenario '{scenario}'. Expected one of {list(rates_map)}")

    scenarios_dir = _topology_scenarios_dir(topo, base_dir=base_dir)
    effective_seed = int(seed) + SCENARIO_SEED_OFFSETS[scenario]

    if int(seed) == 42:
        canonical = os.path.join(scenarios_dir, f"scenario_{scenario}.rou.xml")
        if os.path.exists(canonical):
            return canonical
        mix = sample_fleet_mix(random.Random(effective_seed))
        vehicles = generate_scenario_vehicles(
            rates_map[scenario],
            duration=duration,
            seed=effective_seed,
            topology=topo,
            fleet_mix=mix,
        )
        write_rou_file(canonical, vehicles, fleet_mix=mix)
        return canonical

    variant_dir = os.path.join(scenarios_dir, "seed_variants")
    variant_path = os.path.join(variant_dir, f"scenario_{scenario}_seed{int(seed)}.rou.xml")
    if os.path.exists(variant_path):
        return variant_path

    mix = sample_fleet_mix(random.Random(effective_seed))
    vehicles = generate_scenario_vehicles(
        rates_map[scenario],
        duration=duration,
        seed=effective_seed,
        topology=topo,
        fleet_mix=mix,
    )
    write_rou_file(variant_path, vehicles, fleet_mix=mix)
    return variant_path


def generate_fd_route_file(
    topology: str,
    demand_veh_h: float,
    seed: int = 42,
    base_dir: str | None = None,
    duration: float = 3600.0,
) -> str:
    """Generate or reuse a route file for Fundamental Diagram demand sweep."""
    topo = _normalize_topology(topology)
    shares = TOPOLOGY_AXIS_SHARES[topo]
    rates = {d: float(demand_veh_h) * share for d, share in shares.items()}
    root_dir = base_dir if base_dir is not None else os.path.join(PROJECT_DIR, "scenarios")
    fd_dir = os.path.join(root_dir, "fd", topo)
    demand_int = int(round(float(demand_veh_h)))
    filepath = os.path.join(fd_dir, f"fd_{topo}_{demand_int}vph_seed{int(seed)}.rou.xml")
    if os.path.exists(filepath):
        return filepath

    eff_seed = int(seed) + demand_int
    mix = sample_fleet_mix(random.Random(eff_seed))
    vehicles = generate_scenario_vehicles(
        rates_by_direction=rates,
        duration=duration,
        seed=eff_seed,
        topology=topo,
        fleet_mix=mix,
    )
    write_rou_file(filepath, vehicles, fleet_mix=mix)
    return filepath


def count_scenario_demand(route_file: str, sim_max_time: float = 3600.0) -> tuple[int, float]:
    """Count vehicles scheduled to depart within [0, sim_max_time) and return (count, veh/h)."""
    root = ET.parse(route_file).getroot()
    veh_count = sum(
        1 for elem in root.findall("vehicle") if float(elem.get("depart", "0.0")) < float(sim_max_time)
    )
    demand_vph = (float(veh_count) / max(float(sim_max_time), 1.0)) * 3600.0
    return veh_count, demand_vph


def generate_all_scenarios(
    base_dir: str | None = None,
    seed: int = 42,
    topology: str = "5x3",
    fd_sweep: bool = False,
) -> None:
    """Generate canonical seed=42 scenarios for the requested topology ('3x3' or '5x3')."""
    topo = _normalize_topology(topology)
    out_dir = _topology_scenarios_dir(topo, base_dir=base_dir)
    rates_map = TOPOLOGY_SCENARIOS[topo]

    if topo == "3x3":
        specs = [
            ("normal", "3x3 Scenario 1: Normal (6,000 veh/h, 50% NS / 50% EW, 60/20/20 turns)"),
            ("peak", "3x3 Scenario 2: Peak (7,500 veh/h, 50% NS / 50% EW, 60/20/20 turns)"),
        ]
    else:
        specs = [
            ("normal", "5x3 Scenario 1: Normal (8,000 veh/h, 60% NS / 40% EW, NS 60/20/20, EW 20/20/60)"),
            ("peak", "5x3 Scenario 2: Peak (11,500 veh/h, 60% NS / 40% EW, NS 60/20/20, EW 20/20/60)"),
        ]

    for name, label in specs:
        eff_seed = seed + SCENARIO_SEED_OFFSETS[name]
        mix = sample_fleet_mix(random.Random(eff_seed))
        vehicles = generate_scenario_vehicles(
            rates_map[name],
            duration=3600.0,
            seed=eff_seed,
            topology=topo,
            fleet_mix=mix,
        )
        filepath = os.path.join(out_dir, f"scenario_{name}.rou.xml")
        write_rou_file(filepath, vehicles, fleet_mix=mix)
        summarize_vehicles(label, vehicles)

    if fd_sweep:
        for level in FD_DEMAND_LEVELS[topo]:
            fpath = generate_fd_route_file(topo, level, seed=seed, base_dir=base_dir)
            print(f"[FD Sweep/{topo}] Generated {level} veh/h -> {fpath}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SUMO traffic scenarios (3x3 and/or 5x3).")
    parser.add_argument(
        "--topology",
        choices=["3x3", "5x3", "all"],
        default="all",
        help="Topology to generate scenarios for (default: all).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base seed (default: 42).")
    parser.add_argument(
        "--fd-sweep",
        action="store_true",
        help="Also generate 10-level Fundamental Diagram demand sweep route files.",
    )
    args = parser.parse_args()
    targets = ["3x3", "5x3"] if args.topology == "all" else [args.topology]
    for topo in targets:
        generate_all_scenarios(seed=args.seed, topology=topo, fd_sweep=args.fd_sweep)


if __name__ == "__main__":
    main()
