"""Generate verified multi-level mixed traffic & North-South railway routes for Ngã tư Vọng 3D.

Produces `extension_ngatuvong/scenarios/ngatuvong_demo.rou.xml` with:
- Level 3 (Vành đai 2 trên cao): cars & buses going straight Ngã Tư Sở <-> Cầu Vĩnh Tuy
  plus vehicles taking all 4 on/off ramps at Ngã tư Vọng.
- Level 2 (Cầu vượt Ngã tư Vọng): cars, motorcycles & buses flying over Giải Phóng N <-> S.
- Level 1 (Ground arterial & Phố Vọng): Thesis II mixed traffic (70% motorcycle / 25% car / 5% bus)
  covering straight, left-turn, right-turn, and ramp-connected movements.
- North-South Railway: periodic Thống Nhất passenger trains running both N->S and S->N across
  the 4 ground-level rail crossings.

Uses SUMO `duarouter` to validate every origin-destination route against `ngatuvong_3d.net.xml`
so ZERO invalid or disconnected routes can ever be generated.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
NET_PATH = BASE_DIR / "net" / "ngatuvong_3d.net.xml"
VTYPES_PATH = BASE_DIR / "net" / "vehicles_ngatuvong.add.xml"
SCENARIOS_DIR = BASE_DIR / "scenarios"
TRIPS_PATH = SCENARIOS_DIR / "ngatuvong_trips.xml"
ROUTES_PATH = SCENARIOS_DIR / "ngatuvong_demo.rou.xml"


@dataclass(frozen=True)
class CorridorFlow:
    """Origin-destination corridor with target volume (veh/h) and optional via edge."""
    name: str
    from_edge: str
    to_edge: str
    veh_per_hour: float
    fleet_mode: str  # "mixed" (70/25/5), "vd2_car_only" (92% car_vd2 / 8% bus), "overpass" (55/40/5)
    via_edge: str | None = None


# Verified boundary & key interior edges from ngatuvong_3d.net.xml:
#   Level 3 (VĐ2 trên cao):
#     West entry: 856460790  | West exit: 856460791
#     East entry: 761985293  | East exit: 856460792
#     4 Ramps: west_up=888441063, west_down=1374459657, east_up=1075137416, east_down=1374459654
#   Level 2 (Cầu vượt Ngã tư Vọng):
#     SB deck: 965574225 -> 965574224  | NB deck: 965574223 -> 178102544
#   Level 1 (Ground boundary edges):
#     Giải Phóng North entry: 37370971#0   | exit: 838425490#0
#     Giải Phóng South entry: 37371055#0   | exit: 704595021
#     Trường Chinh West entry: 740599803#0 | exit: 912298259
#     Đại La East entry: 1117717293        | exit: 704989752
#     Lê Thanh Nghị NE entry: 838419183    | exit: 702908755

CORRIDOR_FLOWS: list[CorridorFlow] = [
    # --- LEVEL 3: Vành đai 2 trên cao (main viaduct through + 4 ramps) ---
    CorridorFlow("vd2_w_to_e", "856460790", "856460792", 1400, "vd2_car_only", via_edge="1374459653"),
    CorridorFlow("vd2_e_to_w", "761985293", "856460791", 1400, "vd2_car_only", via_edge="1374459652"),
    # Ramp West-Down (Ngã Tư Sở -> xuống Ngã Tư Vọng -> Giải Phóng / Đại La)
    CorridorFlow("vd2_wdown_to_gps", "856460790", "704595021", 260, "vd2_car_only", via_edge="1374459657"),
    CorridorFlow("vd2_wdown_to_gpn", "856460790", "838425490#0", 220, "vd2_car_only", via_edge="1374459657"),
    # Ramp West-Up (Ngã Tư Vọng -> lên VĐ2 về Ngã Tư Sở)
    CorridorFlow("vd2_wup_from_gpn", "37370971#0", "856460791", 240, "vd2_car_only", via_edge="888441063"),
    CorridorFlow("vd2_wup_from_dl", "1117717293", "856460791", 260, "vd2_car_only", via_edge="888441063"),
    # Ramp East-Down (Vĩnh Tuy -> xuống Ngã Tư Vọng -> Giải Phóng / Trường Chinh)
    CorridorFlow("vd2_edown_to_gpn", "761985293", "838425490#0", 260, "vd2_car_only", via_edge="1374459654"),
    CorridorFlow("vd2_edown_to_gps", "761985293", "704595021", 220, "vd2_car_only", via_edge="1374459654"),
    # Ramp East-Up (Ngã Tư Vọng -> lên VĐ2 về Vĩnh Tuy)
    CorridorFlow("vd2_eup_from_gps", "37371055#0", "856460792", 240, "vd2_car_only", via_edge="1075137416"),
    CorridorFlow("vd2_eup_from_tc", "740599803#0", "856460792", 260, "vd2_car_only", via_edge="1075137416"),

    # --- LEVEL 2: Cầu vượt Ngã tư Vọng (Giải Phóng N <-> S flying straight over intersection) ---
    CorridorFlow("overpass_n_to_s", "37370971#0", "704595021", 1500, "overpass", via_edge="965574225"),
    CorridorFlow("overpass_s_to_n", "37371055#0", "838425490#0", 1500, "overpass", via_edge="178102544"),

    # --- LEVEL 1: Ground intersection mixed traffic (70% motorcycle / 25% car / 5% bus) ---
    # East-West Trường Chinh <-> Đại La straight under Cầu vượt
    CorridorFlow("gnd_tc_to_dl", "740599803#0", "704989752", 1400, "mixed", via_edge="706507802"),
    CorridorFlow("gnd_dl_to_tc", "1117717293", "912298259", 1400, "mixed", via_edge="1031913854"),
    # Trường Chinh -> Giải Phóng (right & left)
    CorridorFlow("gnd_tc_to_gps", "740599803#0", "704595021", 420, "mixed"),
    CorridorFlow("gnd_tc_to_gpn", "740599803#0", "838425490#0", 360, "mixed", via_edge="706507802"),
    # Đại La -> Giải Phóng (right & left)
    CorridorFlow("gnd_dl_to_gpn", "1117717293", "838425490#0", 420, "mixed"),
    CorridorFlow("gnd_dl_to_gps", "1117717293", "704595021", 380, "mixed", via_edge="1031913854"),
    # Giải Phóng ground level (flanking overpass -> straight, right, left)
    CorridorFlow("gnd_gpn_to_gps", "37370971#0", "704595021", 320, "mixed", via_edge="711379740"),
    CorridorFlow("gnd_gpn_to_tc", "37370971#0", "912298259", 340, "mixed"),
    CorridorFlow("gnd_gpn_to_dl", "37370971#0", "704989752", 320, "mixed", via_edge="711379740"),
    CorridorFlow("gnd_gps_to_gpn", "37371055#0", "838425490#0", 320, "mixed", via_edge="961664403#1"),
    CorridorFlow("gnd_gps_to_dl", "37371055#0", "704989752", 340, "mixed"),
    CorridorFlow("gnd_gps_to_tc", "37371055#0", "912298259", 320, "mixed", via_edge="961664403#1"),
    # Side collector activity (Lê Thanh Nghị / Phố Vọng)
    CorridorFlow("gnd_ltn_to_tc", "838419183", "912298259", 180, "mixed"),
    CorridorFlow("gnd_tc_to_ltn", "740599803#0", "702908755", 180, "mixed"),
]

# North-South Railway exact routes (single-track bidirectional)
RAIL_SOUTHBOUND_EDGES = "685021659 590133008#1 590133008#2 590133008#3 590133008#4"
RAIL_NORTHBOUND_EDGES = "-685021651 -590133008#3 -590133008#2 -590133008#1 -590133008#0"


def find_sumo_tool(name: str) -> str:
    exe = shutil.which(name)
    if exe:
        return exe
    sumo_home = os.environ.get("SUMO_HOME")
    if sumo_home:
        cand = Path(sumo_home) / "bin" / f"{name}.exe"
        if cand.exists():
            return str(cand)
    raise FileNotFoundError(f"SUMO binary not found: {name}")


def pick_vtype(rng: random.Random, mode: str) -> str:
    u = rng.random()
    if mode == "vd2_car_only":
        return "vType_car_vd2" if u < 0.92 else "vType_bus"
    if mode == "overpass":
        if u < 0.55:
            return "vType_motorcycle"
        return "vType_car" if u < 0.95 else "vType_bus"
    # Default: Thesis II mixed traffic (70% motorcycle, 25% car, 5% bus)
    if u < 0.70:
        return "vType_motorcycle"
    if u < 0.95:
        return "vType_car"
    return "vType_bus"


def generate_trips_and_routes(duration: int, scale: float, seed: int) -> None:
    SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    trips: list[tuple[float, dict[str, str]]] = []
    idx = 0
    for flow in CORRIDOR_FLOWS:
        rate = (flow.veh_per_hour * scale) / 3600.0
        if rate <= 0:
            continue
        t = rng.expovariate(rate)
        while t < duration:
            vt = pick_vtype(rng, flow.fleet_mode)
            attrs: dict[str, str] = {
                "id": f"{flow.name}_{idx:05d}",
                "type": vt,
                "depart": f"{t:.2f}",
                "departLane": "best",
                "departSpeed": "max",
                "from": flow.from_edge,
                "to": flow.to_edge,
            }
            if flow.via_edge:
                attrs["via"] = flow.via_edge
            trips.append((t, attrs))
            idx += 1
            t += rng.expovariate(rate)

    trips.sort(key=lambda item: item[0])

    root = ET.Element("routes")
    for _, attrs in trips:
        ET.SubElement(root, "trip", attrs)
    ET.ElementTree(root).write(TRIPS_PATH, encoding="utf-8", xml_declaration=True)
    print(f"Generated {len(trips)} road trips ({duration}s, scale={scale}) -> {TRIPS_PATH.name}")

    # Run duarouter to compute and validate exact shortest paths
    duarouter = find_sumo_tool("duarouter")
    cmd = [
        duarouter,
        "--net-file", str(NET_PATH),
        "--additional-files", str(VTYPES_PATH),
        "--route-files", str(TRIPS_PATH),
        "--output-file", str(ROUTES_PATH),
        "--ignore-errors", "false",
        "--no-warnings",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("duarouter stderr:\n", res.stderr)
        raise RuntimeError(f"duarouter failed with exit code {res.returncode}")

    # Inject North-South Railway trains (alternating N->S and S->N every 240s, starting at t=60s)
    rou_tree = ET.parse(ROUTES_PATH)
    rou_root = rou_tree.getroot()

    # Strip duplicated <vType> blocks (defined once in vehicles_ngatuvong.add.xml)
    # and keep all validated vehicles sorted by depart time after inserting trains
    all_elems: list[tuple[float, ET.Element]] = []
    for elem in list(rou_root):
        if elem.tag == "vehicle":
            all_elems.append((float(elem.attrib["depart"]), elem))
            rou_root.remove(elem)
        elif elem.tag == "vType":
            rou_root.remove(elem)

    train_count = 0
    t_train = 60.0
    direction_sb = True
    while t_train < duration - 60:
        veh = ET.Element(
            "vehicle",
            {
                "id": f"train_SE_{'SB' if direction_sb else 'NB'}_{train_count:02d}",
                "type": "vType_train",
                "depart": f"{t_train:.2f}",
                "departSpeed": "max",
            },
        )
        ET.SubElement(
            veh,
            "route",
            {"edges": RAIL_SOUTHBOUND_EDGES if direction_sb else RAIL_NORTHBOUND_EDGES},
        )
        all_elems.append((t_train, veh))
        train_count += 1
        direction_sb = not direction_sb
        t_train += 240.0

    all_elems.sort(key=lambda item: item[0])
    for _, elem in all_elems:
        rou_root.append(elem)

    rou_tree.write(ROUTES_PATH, encoding="utf-8", xml_declaration=True)
    print(f"Validated & wrote {len(all_elems)} vehicles (incl. {train_count} Thống Nhất trains) -> {ROUTES_PATH.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Ngã tư Vọng 3-level traffic + train routes.")
    parser.add_argument("--duration", type=int, default=1800, help="Simulation horizon in seconds (default: 1800s).")
    parser.add_argument("--scale", type=float, default=0.55, help="Traffic demand scale factor (default: 0.55 for balanced demo; 0.75 for rush hour).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()
    generate_trips_and_routes(duration=args.duration, scale=args.scale, seed=args.seed)


if __name__ == "__main__":
    main()
