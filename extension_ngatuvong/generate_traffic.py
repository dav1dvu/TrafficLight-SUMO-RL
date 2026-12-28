"""Generate verified 4-level 5-intersection mixed traffic & North-South railway routes.

Produces:
  - `extension_ngatuvong/scenarios/ngatuvong_demo.rou.xml` (validated via SUMO `duarouter`)
  - `extension_ngatuvong/scenarios/ngatuvong_warmstart_t100.xml` (100s warm-start snapshot)

Traffic covers ALL 4 vertical levels and ALL 5 interconnected intersections:
  - Level 3 (+14m): Vành đai 2 trên cao (Ngã Tư Sở <-> Ngã Tư Vọng <-> Vĩnh Tuy + 4 NTV ramps)
  - Level 2 (+6m):  Cầu vượt Ngã tư Vọng (Giải Phóng N <-> S flying straight over Ngã tư Vọng)
  - Level 0 (-6m):  Hầm chui Kim Liên (Xã Đàn <-> Đại Cồ Việt) & Hầm chui Kim Đồng (Định Công <-> Kim Đồng)
  - Level 1 (0m):   Interconnected mixed traffic (70% motorcycle / 25% car / 5% bus) across:
      1. Ngã tư Vọng (Giải Phóng - Trường Chinh - Đại La)
      2. Trường Chinh - Lê Trọng Tấn - Tôn Thất Tùng
      3. Đại La - Trần Đại Nghĩa
      4. Nút giao Kim Liên (mặt đất trên hầm: Giải Phóng - Lê Duẩn - Đại Cồ Việt - Xã Đàn)
      5. Nút giao Kim Đồng (mặt đất trên hầm: Giải Phóng - Kim Đồng - Định Công)
  - North-South Railway (4.83 km): Thống Nhất trains running both N->S and S->N across all 10 rail crossings.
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
TLS_PATH = BASE_DIR / "net" / "tls_ngatuvong_160s.add.xml"
SCENARIOS_DIR = BASE_DIR / "scenarios"
TRIPS_PATH = SCENARIOS_DIR / "ngatuvong_trips.xml"
ROUTES_PATH = SCENARIOS_DIR / "ngatuvong_demo.rou.xml"
WARMSTART_PATH = SCENARIOS_DIR / "ngatuvong_warmstart_t100.xml"


@dataclass(frozen=True)
class CorridorFlow:
    """Origin-destination corridor with target volume (veh/h) and optional via edge."""

    name: str
    from_edge: str
    to_edge: str
    veh_per_hour: float
    fleet_mode: str  # "mixed" (70/25/5), "vd2_car_only" (92% car_vd2 / 8% bus), "overpass" (55/40/5)
    via_edge: str | None = None


# Verified boundary & key interior edges from the 5-intersection ngatuvong_3d.net.xml:
#   VĐ2 trên cao (+14m):
#     West entry ramp (NTS): 761985292   | West exit ramp (NTS): 856460789
#     East entry (Vĩnh Tuy): 761985293   | East exit (Vĩnh Tuy): 856460792
#     4 NTV ramps: west_up=888441063, west_down=1374459657, east_up=1075137416, east_down=1374459654
#   Cầu vượt Ngã tư Vọng (+6m):
#     SB deck: 965574225 | NB deck: 178102544
#   Hầm chui Kim Liên (-6m):
#     EB (Xã Đàn -> Đại Cồ Việt): 38095070 | WB (Đại Cồ Việt -> Xã Đàn): 37862085
#   Hầm chui Kim Đồng (-6m):
#     EB (Định Công -> Kim Đồng): 1289419266 | WB (Kim Đồng -> Định Công): 1289419264
#   Ground network boundaries:
#     Lê Duẩn North:       entry=601529284#0   | exit=-1396192123
#     Giải Phóng South:    entry=945322273#0   | exit=1298906827
#     Trường Chinh West:   entry=848915391     | exit=848915392
#     Đại La East:         entry=1117717293#0  | exit=704989752#1
#     Xã Đàn West:         entry=136557833#0   | exit=1333362366
#     Đại Cồ Việt East:    entry=397989527     | exit=875229044#1
#     VĐ 2.5 Định Công W:  entry=1456413967    | exit=1494487902
#     Kim Đồng / Tân Mai E:entry=704570681     | exit=599191529
#     Tôn Thất Tùng North: entry=-1395144950#2 | exit=1395144950#0
#     Lê Trọng Tấn South:  entry=-706796216#1  | exit=956690102#0
#     Trần Đại Nghĩa N/S:  N_entry=953227384, N_exit=-37731777#3 | S_entry=-369969171, S_exit=369969171
#     Lê Thanh Nghị East:  entry=28924692#0    | exit=702906185#2

CORRIDOR_FLOWS: list[CorridorFlow] = [
    # --- LEVEL 3 (+14m): Vành đai 2 trên cao (main viaduct through + 4 Ngã tư Vọng ramps) ---
    CorridorFlow("vd2_w_to_e", "761985292", "856460792", 1100, "vd2_car_only", via_edge="1374459653"),
    CorridorFlow("vd2_e_to_w", "761985293", "856460789", 1100, "vd2_car_only", via_edge="1374459652"),
    CorridorFlow("vd2_wdown_to_gps", "761985292", "1298906827", 220, "vd2_car_only", via_edge="1374459657"),
    CorridorFlow("vd2_wdown_to_gpn", "761985292", "-1396192123", 200, "vd2_car_only", via_edge="1374459657"),
    CorridorFlow("vd2_wup_from_gpn", "601529284#0", "856460789", 200, "vd2_car_only", via_edge="888441063"),
    CorridorFlow("vd2_wup_from_dl", "1117717293#0", "856460789", 220, "vd2_car_only", via_edge="888441063"),
    CorridorFlow("vd2_edown_to_gpn", "761985293", "-1396192123", 220, "vd2_car_only", via_edge="1374459654"),
    CorridorFlow("vd2_edown_to_gps", "761985293", "1298906827", 200, "vd2_car_only", via_edge="1374459654"),
    CorridorFlow("vd2_eup_from_gps", "945322273#0", "856460792", 200, "vd2_car_only", via_edge="1075137416"),
    CorridorFlow("vd2_eup_from_tc", "848915391", "856460792", 220, "vd2_car_only", via_edge="1075137416"),

    # --- LEVEL 2 (+6m): Cầu vượt Ngã tư Vọng (Lê Duẩn <-> Giải Phóng <-> Giáp Bát) ---
    CorridorFlow("overpass_n_to_s", "601529284#0", "1298906827", 1050, "overpass", via_edge="965574225"),
    CorridorFlow("overpass_s_to_n", "945322273#0", "-1396192123", 1050, "overpass", via_edge="178102544"),

    # --- LEVEL 0 (-6m): Hầm chui Kim Liên (Vành đai 1: Xã Đàn <-> Đại Cồ Việt) ---
    CorridorFlow("tunnel_kl_eb", "136557833#0", "875229044#1", 1000, "overpass", via_edge="38095070"),
    CorridorFlow("tunnel_kl_wb", "397989527", "1333362366", 1000, "overpass", via_edge="37862085"),

    # --- LEVEL 0 (-6m): Hầm chui Kim Đồng - Giải Phóng (Vành đai 2.5: Định Công <-> Kim Đồng) ---
    CorridorFlow("tunnel_kd_eb", "1456413967", "599191529", 950, "overpass", via_edge="1289419266"),
    CorridorFlow("tunnel_kd_wb", "704570681", "1494487902", 950, "overpass", via_edge="1289419264"),

    # --- LEVEL 1 (0m): Main East-West Ground Corridor (TC-LTT-TTT <-> Ngã tư Vọng <-> Đại La-TĐN) ---
    # Split Trường Chinh ground flows realistically between inner under-viaduct lanes (764842481#1 EB / 764842478#0 WB)
    # and outer frontage lanes (848915397 EB / 704641291#0 WB) flanking the VĐ2 ramps!
    CorridorFlow("gnd_tc_to_dl_in", "848915391", "704989752#1", 450, "mixed", via_edge="764842481#1 706507802"),
    CorridorFlow("gnd_tc_to_dl_out", "848915391", "704989752#1", 500, "mixed", via_edge="848915397 706507802"),
    CorridorFlow("gnd_dl_to_tc_in", "1117717293#0", "848915392", 570, "mixed", via_edge="1031913854 764842478#0"),
    CorridorFlow("gnd_dl_to_tc_out", "1117717293#0", "848915392", 380, "mixed", via_edge="1031913854 704641291#0"),
    # Ngã tư Vọng ground turns (Trường Chinh / Đại La <-> Giải Phóng N/S)
    CorridorFlow("gnd_tc_to_gps", "848915391", "1298906827", 300, "mixed", via_edge="848915397"),
    CorridorFlow("gnd_tc_to_gpn", "848915391", "-1396192123", 260, "mixed", via_edge="764842481#1 706507802"),
    CorridorFlow("gnd_dl_to_gpn", "1117717293#0", "-1396192123", 300, "mixed"),
    CorridorFlow("gnd_dl_to_gps", "1117717293#0", "1298906827", 280, "mixed", via_edge="1031913854"),
    CorridorFlow("gnd_gpn_to_tc", "601529284#0", "848915392", 260, "mixed", via_edge="704641291#0"),
    CorridorFlow("gnd_gpn_to_dl", "601529284#0", "704989752#1", 240, "mixed", via_edge="711379740"),
    CorridorFlow("gnd_gps_to_dl", "945322273#0", "704989752#1", 260, "mixed"),
    CorridorFlow("gnd_gps_to_tc", "945322273#0", "848915392", 240, "mixed", via_edge="961664403#1 764842478#0"),

    # --- Node West: Trường Chinh - Tôn Thất Tùng - Lê Trọng Tấn ---
    CorridorFlow("w_ttt_to_ltt", "-1395144950#2", "956690102#0", 360, "mixed"),
    CorridorFlow("w_ltt_to_ttt", "-706796216#1", "1395144950#0", 360, "mixed"),
    CorridorFlow("w_ttt_to_dl", "-1395144950#2", "704989752#1", 220, "mixed", via_edge="764842481#1"),
    CorridorFlow("w_ltt_to_tcw", "-706796216#1", "848915392", 220, "mixed"),
    CorridorFlow("w_dl_to_ttt", "1117717293#0", "1395144950#0", 200, "mixed", via_edge="704641291#0"),
    CorridorFlow("w_tcw_to_ltt", "848915391", "956690102#0", 200, "mixed"),

    # --- Node East: Đại La - Trần Đại Nghĩa & Lê Thanh Nghị ---
    CorridorFlow("e_tdn_n_to_s", "953227384", "369969171", 280, "mixed"),
    CorridorFlow("e_tdn_s_to_n", "-369969171", "-37731777#3", 280, "mixed"),
    CorridorFlow("e_tdn_to_tc", "953227384", "848915392", 200, "mixed", via_edge="764842478#0"),
    CorridorFlow("e_ltn_to_tc", "28924692#0", "848915392", 180, "mixed", via_edge="704641291#0"),
    CorridorFlow("e_tc_to_ltn", "848915391", "702906185#2", 180, "mixed", via_edge="764842481#1"),

    # --- Node North: Nút giao Kim Liên (mặt đất trên hầm) ---
    CorridorFlow("n_ld_to_dcv", "601529284#0", "875229044#1", 280, "mixed"),
    CorridorFlow("n_ld_to_xd", "601529284#0", "1333362366", 260, "mixed"),
    CorridorFlow("n_dcv_to_ld", "397989527", "-1396192123", 260, "mixed"),
    CorridorFlow("n_dcv_to_gps", "397989527", "1298906827", 280, "mixed"),
    CorridorFlow("n_xd_to_ld", "136557833#0", "-1396192123", 260, "mixed"),
    CorridorFlow("n_xd_to_gps", "136557833#0", "1298906827", 280, "mixed"),
    CorridorFlow("n_gps_to_dcv", "945322273#0", "875229044#1", 260, "mixed"),
    CorridorFlow("n_gps_to_xd", "945322273#0", "1333362366", 260, "mixed"),

    # --- Node South: Nút giao Kim Đồng - Giải Phóng - Định Công (mặt đất trên hầm — ngã tư 4 hướng) ---
    CorridorFlow("s_dc_surf_to_kd", "1456413967", "599191529", 260, "mixed", via_edge="99100000001#0"),
    CorridorFlow("s_kd_surf_to_dc", "704570681", "1494487902", 260, "mixed", via_edge="99100000002#2"),
    CorridorFlow("s_gpn_to_kd", "601529284#0", "599191529", 260, "mixed", via_edge="38136704"),
    CorridorFlow("s_kd_to_gpn", "704570681", "-1396192123", 260, "mixed", via_edge="38136703"),
    CorridorFlow("s_kd_to_gps", "704570681", "1298906827", 240, "mixed", via_edge="38136703"),
    CorridorFlow("s_gps_to_kd", "945322273#0", "599191529", 240, "mixed", via_edge="38136704"),
    CorridorFlow("s_dc_to_gpn", "1456413967", "-1396192123", 220, "mixed", via_edge="99100000001#0"),
    CorridorFlow("s_gpn_to_dc", "601529284#0", "1494487902", 220, "mixed", via_edge="99100000002#2"),
]

# Full 4.83 km North-South Railway exact route (Kim Liên -> Phương Mai -> Ngã tư Vọng -> Kim Đồng)
RAIL_SOUTHBOUND_EDGES = (
    "685021658 391133906#0 391133906#1 391133906#2 "
    "685021659#0 685021659#1 590133008#1 590133008#2 590133008#3 590133008#4 "
    "391133907#0 391133907#1 391133907#3"
)
RAIL_NORTHBOUND_EDGES = (
    "-391133907#3 -391133907#1 -391133907#0 -685021649 -590133008#3 -590133008#2 -590133008#1 "
    "-590133008#0 -685021659#0 -391133906#2 -391133906#1 -391133906#0 -685021658"
)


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
    # Thesis II mixed traffic (70% motorcycle, 25% car, 5% bus)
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
    print(f"Generated {len(trips)} road trips across 5 intersections ({duration}s, scale={scale}) -> {TRIPS_PATH.name}")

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
        print("duarouter stderr:\n", res.stderr[:3000])
        raise RuntimeError(f"duarouter failed with exit code {res.returncode}")

    rou_tree = ET.parse(ROUTES_PATH)
    rou_root = rou_tree.getroot()

    all_elems: list[tuple[float, ET.Element]] = []
    for elem in list(rou_root):
        if elem.tag == "vehicle":
            all_elems.append((float(elem.attrib["depart"]), elem))
            rou_root.remove(elem)
        elif elem.tag == "vType":
            rou_root.remove(elem)

    # Inject North-South Railway trains (alternating N->S and S->N every 260s, starting at t=40s)
    # Long 4.83 km track takes ~290s at 60 km/h, so 300s spacing guarantees zero head-on rail deadlock!
    train_count = 0
    t_train = 30.0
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
        t_train += 340.0

    all_elems.sort(key=lambda item: item[0])
    for _, elem in all_elems:
        rou_root.append(elem)

    rou_tree.write(ROUTES_PATH, encoding="utf-8", xml_declaration=True)
    print(f"Validated & wrote {len(all_elems)} vehicles (incl. {train_count} Thống Nhất trains) -> {ROUTES_PATH.name}")

    # Rebuild warm-start state at t=100s so GUI & 3D replay always launch populated with zero mismatch
    WARMSTART_PATH.unlink(missing_ok=True)
    sumo_bin = find_sumo_tool("sumo")
    ws_cmd = [
        sumo_bin,
        "--net-file", str(NET_PATH),
        "--route-files", str(ROUTES_PATH),
        "--additional-files", f"{VTYPES_PATH},{TLS_PATH}",
        "--begin", "0",
        "--end", "101",
        "--step-length", "1.0",
        "--lateral-resolution", "0.8",
        "--collision.action", "warn",
        "--collision.mingap-factor", "0.0",
        "--save-state.times", "100",
        "--save-state.files", str(WARMSTART_PATH),
        "--no-step-log", "true",
    ]
    print("Generating t=100s warm-start state snapshot ...")
    ws_res = subprocess.run(ws_cmd, capture_output=True, text=True)
    if ws_res.returncode != 0 or not WARMSTART_PATH.exists():
        print("Warm-start stderr:\n", ws_res.stderr[:2500])
        raise RuntimeError(f"Warm-start generation failed with code {ws_res.returncode}")
    print(f"Saved warm-start snapshot -> {WARMSTART_PATH.name} ({WARMSTART_PATH.stat().st_size/1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 4-level 5-intersection traffic + train routes.")
    parser.add_argument("--duration", type=int, default=1800, help="Simulation horizon in seconds (default: 1800s).")
    parser.add_argument("--scale", type=float, default=0.675, help="Traffic demand scale factor (default: 0.675 = +50%% verified dense 5-node demo).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()
    generate_trips_and_routes(duration=args.duration, scale=args.scale, seed=args.seed)


if __name__ == "__main__":
    main()
