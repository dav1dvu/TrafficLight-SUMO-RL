"""Export real SUMO 3D geometry, buildings, bridge piers, TLS states, and FCD trajectories
for the standalone Three.js WebGL 3D Viewer (`extension_ngatuvong/viewer3d/`).

Zero fake trajectories: runs `sumo` on `ngatuvong_3d.sumocfg` from the verified t=100s warm-start
to t=400s (5 minutes = ~2 full 160s signal cycles + 2 Thống Nhất trains) and exports compact JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
NET_PATH = BASE_DIR / "net" / "ngatuvong_3d.net.xml"
POLY_PATH = BASE_DIR / "net" / "ngatuvong_landscape.poly.xml"
TLS_PATH = BASE_DIR / "net" / "tls_ngatuvong_160s.add.xml"
DECALS_PATH = BASE_DIR / "bg" / "bg_decals.xml"
SUMOCFG_PATH = BASE_DIR / "ngatuvong_3d.sumocfg"

VIEWER_DATA_DIR = BASE_DIR / "viewer3d" / "data"
STATIC_JSON_PATH = VIEWER_DATA_DIR / "scene_static.json"
REPLAY_JSON_PATH = VIEWER_DATA_DIR / "traffic_replay.json"

CENTER_X = 1516.0
CENTER_Y = 1173.0
CLIP_RADIUS = 850.0  # Keep full 3-level interchange, 4 ramps, Phố Vọng, railway & skyline

VTYPE_INDEX = {
    "vType_motorcycle": 0,
    "vType_car": 1,
    "vType_car_vd2": 2,
    "vType_bus": 3,
    "vType_train": 4,
}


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


def parse_shape_3d(shape_str: str) -> list[list[float]]:
    """Parse SUMO shape string into local Three.js-friendly [x, y, z] (SUMO coords centered at Ngã tư Vọng)."""
    pts: list[list[float]] = []
    for tok in shape_str.strip().split():
        parts = [float(v) for v in tok.split(",")]
        x = round(parts[0] - CENTER_X, 2)
        y = round(parts[1] - CENTER_Y, 2)
        z = round(parts[2], 2) if len(parts) > 2 else 0.0
        pts.append([x, y, z])
    return pts


def any_point_within(pts: list[list[float]], radius: float) -> bool:
    return any(math.hypot(p[0], p[1]) <= radius for p in pts)


def export_static_scene() -> None:
    """Extract 3-level road ribbons, railway, buildings, piers, satellite bounds, and TLS schedule."""
    VIEWER_DATA_DIR.mkdir(parents=True, exist_ok=True)
    net_root = ET.parse(NET_PATH).getroot()

    roads: list[dict] = []
    rails: list[dict] = []
    junctions: list[dict] = []

    for edge in net_root.findall("edge"):
        eid = edge.attrib["id"]
        if eid.startswith(":"):
            continue
        lanes = edge.findall("lane")
        if not lanes:
            continue
        allow = lanes[0].attrib.get("allow", "")
        is_rail = allow == "rail"
        lane_width = float(lanes[0].attrib.get("width", "3.2"))
        n_lanes = len(lanes)

        # Build road centerline from middle lane or average of outer lanes
        lane_shapes = [parse_shape_3d(ln.attrib["shape"]) for ln in lanes if "shape" in ln.attrib]
        if not lane_shapes:
            continue
        if not any_point_within(lane_shapes[0], CLIP_RADIUS):
            continue

        if is_rail:
            # Skip duplicate reverse single-track visual overlay (keep forward direction only)
            if eid.startswith("-"):
                continue
            rails.append({"id": eid, "pts": lane_shapes[0], "width": lane_width})
        else:
            # Export each lane ribbon individually for accurate multi-lane width, lane markings & smooth ramps
            max_z = max(p[2] for s in lane_shapes for p in s)
            level = 3 if max_z > 8.0 else (2 if max_z > 0.5 else 1)
            roads.append({
                "id": eid,
                "name": edge.attrib.get("name", ""),
                "level": level,
                "width": round(lane_width, 2),
                "nLanes": n_lanes,
                "lanes": lane_shapes,
            })

    # Export ground junction asphalt patches (fill gaps under Ngã tư Vọng & intersections)
    for junc in net_root.findall("junction"):
        jtype = junc.attrib.get("type", "")
        if jtype in ("internal", "dead_end") or "shape" not in junc.attrib:
            continue
        pts = parse_shape_3d(junc.attrib["shape"])
        if len(pts) < 3 or not any_point_within(pts, CLIP_RADIUS):
            continue
        jz = float(junc.attrib.get("z", "0.0"))
        junctions.append({
            "id": junc.attrib["id"],
            "type": jtype,
            "z": round(jz, 2),
            "pts": [[p[0], p[1]] for p in pts],
        })

    # Export 3D buildings, parks, water, and concrete bridge piers
    buildings: list[dict] = []
    piers: list[dict] = []
    greens: list[dict] = []
    waters: list[dict] = []

    if POLY_PATH.exists():
        poly_root = ET.parse(POLY_PATH).getroot()
        for poly in poly_root.findall("poly"):
            ptype = poly.attrib.get("type", "")
            pts = parse_shape_3d(poly.attrib["shape"])
            if len(pts) < 3 or not any_point_within(pts, CLIP_RADIUS):
                continue
            pts2d = [[p[0], p[1]] for p in pts]
            if ptype == "bridge.pier":
                piers.append({
                    "id": poly.attrib["id"],
                    "h": float(poly.attrib.get("height", "5.5")),
                    "pts": pts2d,
                })
            elif ptype.startswith("building"):
                buildings.append({
                    "id": poly.attrib["id"],
                    "type": ptype,
                    "h": float(poly.attrib.get("height", "12.0")),
                    "pts": pts2d,
                })
            elif any(k in ptype for k in ("water", "river", "stream", "canal")):
                waters.append({"pts": pts2d})
            elif any(k in ptype for k in ("park", "grass", "wood", "garden", "leisure")):
                greens.append({"pts": pts2d})

    # Satellite image placement (single merged decal)
    satellite = None
    if DECALS_PATH.exists():
        dec = ET.parse(DECALS_PATH).getroot().find("decal")
        if dec is not None:
            satellite = {
                "file": "../" + dec.attrib["file"],
                "cx": round(float(dec.attrib["centerX"]) - CENTER_X, 2),
                "cy": round(float(dec.attrib["centerY"]) - CENTER_Y, 2),
                "w": round(float(dec.attrib["width"]), 2),
                "h": round(float(dec.attrib["height"]), 2),
            }

    # Export TLS 160s phase schedule for live 3D signal poles & HUD badge
    tls_phases: list[dict] = []
    if TLS_PATH.exists():
        tl = ET.parse(TLS_PATH).getroot().find("tlLogic")
        if tl is not None:
            phase_labels = [
                ("Trường Chinh ↔ Đại La đi thẳng", "EW_STRAIGHT"),
                ("Chuyển pha & xả gầm cầu (Đ-T)", "EW_FLUSH"),
                ("Xả khoang gầm cầu (Đ-T)", "EW_FLUSH"),
                ("Đèn vàng nội bộ (Đ-T)", "CLEAR"),
                ("Đỏ toàn phần", "CLEAR"),
                ("Đại La rẽ trái → Giải Phóng Nam", "EW_LEFT"),
                ("Xả rẽ trái Đại La → GP Nam", "EW_FLUSH"),
                ("Xả khoang gầm cầu (Đại La)", "EW_FLUSH"),
                ("Đèn vàng nội bộ", "CLEAR"),
                ("Đỏ toàn phần", "CLEAR"),
                ("Trường Chinh rẽ trái → Giải Phóng Bắc", "EW_LEFT"),
                ("Xả rẽ trái Trường Chinh → GP Bắc", "EW_FLUSH"),
                ("Xả khoang gầm cầu (Trường Chinh)", "EW_FLUSH"),
                ("Đèn vàng nội bộ", "CLEAR"),
                ("Đỏ toàn phần", "CLEAR"),
                ("Giải Phóng Bắc ↔ Nam đi thẳng", "NS_STRAIGHT"),
                ("Đèn vàng (Giải Phóng B-N)", "CLEAR"),
                ("Đỏ toàn phần", "CLEAR"),
                ("Giải Phóng rẽ trái → Trường Chinh / Đại La", "NS_LEFT"),
                ("Xả rẽ trái Giải Phóng", "NS_FLUSH"),
                ("Xả khoang gầm cầu (Giải Phóng)", "NS_FLUSH"),
                ("Đèn vàng nội bộ", "CLEAR"),
                ("Đỏ toàn phần", "CLEAR"),
            ]
            for i, ph in enumerate(tl.findall("phase")):
                lbl, code = phase_labels[i] if i < len(phase_labels) else (f"Pha {i}", "OTHER")
                tls_phases.append({
                    "dur": float(ph.attrib["duration"]),
                    "state": ph.attrib["state"],
                    "label": lbl,
                    "code": code,
                })

    payload = {
        "meta": {
            "name": "Nút giao Ngã tư Vọng (Đại La - Giải Phóng - Trường Chinh)",
            "centerSumo": [CENTER_X, CENTER_Y],
            "clipRadius": CLIP_RADIUS,
            "levels": {
                "ground": "0.0 m (3.20 m/làn)",
                "overpass": "6.0 m (Cầu vượt Ngã tư Vọng, 3.50 m/làn)",
                "vd2": "14.0 m (Vành đai 2 trên cao, 3.75 m/làn; cầu dẫn 6.00 m)",
            },
        },
        "satellite": satellite,
        "roads": roads,
        "rails": rails,
        "junctions": junctions,
        "buildings": buildings,
        "piers": piers,
        "greens": greens,
        "waters": waters,
        "tlsPhases": tls_phases,
    }
    STATIC_JSON_PATH.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(
        f"Exported static 3D scene -> {STATIC_JSON_PATH.name} ({STATIC_JSON_PATH.stat().st_size/1024:.1f} KB): "
        f"{len(roads)} roads, {len(rails)} rails, {len(junctions)} junctions, "
        f"{len(buildings)} buildings, {len(piers)} piers."
    )


def export_traffic_replay(start_t: int, end_t: int) -> None:
    """Run SUMO from warm-start state and export real 3D vehicle trajectories as compact JSON."""
    sumo_bin = find_sumo_tool("sumo")
    tmp_fcd = VIEWER_DATA_DIR / "_tmp_fcd_3d.xml"

    cmd = [
        sumo_bin,
        "-c", str(SUMOCFG_PATH),
        "--begin", str(start_t),
        "--end", str(end_t),
        "--fcd-output", str(tmp_fcd),
        "--no-step-log", "true",
    ]
    print(f"Running SUMO ({start_t}s -> {end_t}s) to record real 3D trajectories ...")
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(BASE_DIR))
    if res.returncode != 0:
        print(res.stderr)
        raise RuntimeError(f"SUMO FCD export failed with code {res.returncode}")

    veh_id_map: dict[str, int] = {}
    frames: list[dict] = []

    # Stream-parse FCD XML for memory efficiency
    for _, elem in ET.iterparse(tmp_fcd, events=("end",)):
        if elem.tag != "timestep":
            continue
        t = float(elem.attrib["time"])
        vehs_out: list[list] = []
        counts = [0, 0, 0, 0, 0]
        for v in elem.findall("vehicle"):
            x = float(v.attrib["x"]) - CENTER_X
            y = float(v.attrib["y"]) - CENTER_Y
            if abs(x) > CLIP_RADIUS or abs(y) > CLIP_RADIUS:
                continue
            z = float(v.attrib.get("z", "0.0"))
            ang = float(v.attrib.get("angle", "0.0"))
            vtype = v.attrib.get("type", "vType_car")
            ti = VTYPE_INDEX.get(vtype, 1)
            counts[ti] += 1
            vid_str = v.attrib["id"]
            vid_num = veh_id_map.get(vid_str)
            if vid_num is None:
                vid_num = len(veh_id_map)
                veh_id_map[vid_str] = vid_num
            # Compact tuple: [vid, typeIdx, x, y, z, angleDeg]
            vehs_out.append([vid_num, ti, round(x, 1), round(y, 1), round(z, 2), round(ang, 1)])
        frames.append({"t": round(t, 1), "c": counts, "v": vehs_out})
        elem.clear()

    tmp_fcd.unlink(missing_ok=True)
    replay = {
        "startTime": start_t,
        "endTime": end_t,
        "dt": 1.0,
        "types": ["motorcycle", "car", "car_vd2", "bus", "train"],
        "frames": frames,
    }
    REPLAY_JSON_PATH.write_text(json.dumps(replay, separators=(",", ":")), encoding="utf-8")
    max_v = max((len(f["v"]) for f in frames), default=0)
    trains_seen = sum(1 for f in frames if f["c"][4] > 0)
    print(
        f"Exported real SUMO replay -> {REPLAY_JSON_PATH.name} ({REPLAY_JSON_PATH.stat().st_size/1024:.1f} KB): "
        f"{len(frames)} frames, peak {max_v} simultaneous vehicles, trains visible in {trains_seen} frames."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SUMO 3D scene & real traffic replay for Three.js viewer.")
    parser.add_argument("--start", type=int, default=100, help="Replay start time (default: 100s warm-start).")
    parser.add_argument("--end", type=int, default=420, help="Replay end time (default: 420s = 2 full 160s cycles + 2 trains).")
    args = parser.parse_args()

    export_static_scene()
    export_traffic_replay(start_t=args.start, end_t=args.end)
    print("DONE! Viewer 3D data ready.")


if __name__ == "__main__":
    main()
