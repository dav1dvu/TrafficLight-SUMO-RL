"""Export real SUMO 4-level 3D geometry, buildings, bridge piers, TLS states, and FCD trajectories
for the standalone Three.js WebGL 3D Viewer (`extension_ngatuvong/viewer3d/`).

Includes CAD-grade polyline refinement:
  - Ramer-Douglas-Peucker micro-jitter straightening (eps=0.28m) so straight avenues are razor-straight.
  - Endpoint-pinned corner fillet smoothing on bends (>3 deg) so curves & ramps are silky smooth
    without shifting vehicles off their exact SUMO lanes.
  - Exports elevated/tunnel internal junction connectors so bridges, ramps & tunnels have zero seams.
  - 2-decimal precision (1 cm) eliminating 10 cm coordinate stair-stepping.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from build_ngatuvong_network import INTERSECTION_COORDS_WGS84, wgs84_to_utm48n

NET_PATH = BASE_DIR / "net" / "ngatuvong_3d.net.xml"
POLY_PATH = BASE_DIR / "net" / "ngatuvong_landscape.poly.xml"
TLS_PATH = BASE_DIR / "net" / "tls_ngatuvong_160s.add.xml"
DECALS_PATH = BASE_DIR / "bg" / "bg_decals.xml"
SUMOCFG_PATH = BASE_DIR / "ngatuvong_3d.sumocfg"

VIEWER_DATA_DIR = BASE_DIR / "viewer3d" / "data"
STATIC_JSON_PATH = VIEWER_DATA_DIR / "scene_static.json"
REPLAY_JSON_PATH = VIEWER_DATA_DIR / "traffic_replay.json"

# Generous clip bounds around Ngã tư Vọng covering all 5 intersections + approach buffers
CLIP_X_MIN = -1750.0  # West past Trường Chinh - LTT - TTT (-1350m)
CLIP_X_MAX = 1050.0   # East past Đại La - Trần Đại Nghĩa (+480m) & Tân Mai
CLIP_Y_MIN = -1950.0  # South past Hầm chui Kim Đồng (-1570m)
CLIP_Y_MAX = 1550.0   # North past Hầm chui Kim Liên (+1100m)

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


def compute_center_and_anchors(net_root: ET.Element) -> tuple[float, float, dict[str, list[float]]]:
    """Compute exact SUMO coordinates of Ngã tư Vọng and relative [x, y] of all 5 intersections."""
    loc = net_root.find("location")
    if loc is None:
        raise RuntimeError("Missing <location> in ngatuvong_3d.net.xml")
    off_x, off_y = (float(v) for v in loc.attrib["netOffset"].split(","))

    def to_xy(lon: float, lat: float) -> tuple[float, float]:
        e, n = wgs84_to_utm48n(lon, lat)
        return e + off_x, n + off_y

    cx, cy = to_xy(*INTERSECTION_COORDS_WGS84["ngatuvong"])
    anchors: dict[str, list[float]] = {}
    for key, (lon, lat) in INTERSECTION_COORDS_WGS84.items():
        x, y = to_xy(lon, lat)
        anchors[key] = [round(x - cx, 2), round(y - cy, 2)]
    return cx, cy, anchors


def in_clip_box(x: float, y: float) -> bool:
    return (CLIP_X_MIN <= x <= CLIP_X_MAX) and (CLIP_Y_MIN <= y <= CLIP_Y_MAX)


def any_point_in_box(pts: list[list[float]]) -> bool:
    return any(in_clip_box(p[0], p[1]) for p in pts)


def parse_shape_3d(shape_str: str, cx: float, cy: float, decimals: int = 2) -> list[list[float]]:
    pts: list[list[float]] = []
    for tok in shape_str.strip().split():
        parts = [float(v) for v in tok.split(",")]
        x = round(parts[0] - cx, decimals)
        y = round(parts[1] - cy, decimals)
        z = round(parts[2], 2) if len(parts) > 2 else 0.0
        pts.append([x, y, z])
    return pts


def _pt_seg_dist_3d(p: list[float], a: list[float], b: list[float]) -> tuple[float, float]:
    """Return (2D lateral distance, vertical z deviation) from point p to segment a->b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    seg2 = dx * dx + dy * dy
    if seg2 < 1e-9:
        return math.hypot(p[0] - a[0], p[1] - a[1]), abs(p[2] - a[2])
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / seg2))
    proj_x = a[0] + t * dx
    proj_y = a[1] + t * dy
    proj_z = a[2] + t * (b[2] - a[2])
    return math.hypot(p[0] - proj_x, p[1] - proj_y), abs(p[2] - proj_z)


def _rdp_simplify_3d(pts: list[list[float]], eps_xy: float = 0.28, eps_z: float = 0.08) -> list[list[float]]:
    """Straighten micro-jitter in 2D while preserving vertical bridge/ramp/tunnel z-curves."""
    if len(pts) <= 2:
        return pts
    max_xy = 0.0
    max_z = 0.0
    idx = 0
    a, b = pts[0], pts[-1]
    for i in range(1, len(pts) - 1):
        dxy, dz = _pt_seg_dist_3d(pts[i], a, b)
        if dxy > max_xy or (dxy == max_xy and dz > max_z):
            max_xy = dxy
            max_z = dz
            idx = i
    if max_xy > eps_xy or max_z > eps_z:
        left = _rdp_simplify_3d(pts[: idx + 1], eps_xy, eps_z)
        right = _rdp_simplify_3d(pts[idx:], eps_xy, eps_z)
        return left[:-1] + right
    return [a, b]


def refine_polyline_3d(pts: list[list[float]], eps_xy: float = 0.28, fillet_max: float = 5.5) -> list[list[float]]:
    """Straighten micro-kinks and replace sharp bends with smooth quadratic Bezier fillets.

    Exact start and end points are strictly pinned so junctions and SUMO vehicle lanes stay 100% aligned.
    """
    if len(pts) <= 2:
        return pts

    # 1. Remove duplicate/micro vertices (<0.15m)
    dedup = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) >= 0.15 or abs(p[2] - dedup[-1][2]) >= 0.05:
            dedup.append(p)
    if len(dedup) < 2:
        return [pts[0], pts[-1]]
    dedup[-1] = pts[-1]

    # 2. Straighten OSM GPS micro-wobble on straight avenues
    simp = _rdp_simplify_3d(dedup, eps_xy=eps_xy, eps_z=0.08)
    if len(simp) <= 2:
        return [[round(p[0], 2), round(p[1], 2), round(p[2], 2)] for p in simp]

    # 3. Replace bends (> 2.5 deg) with smooth quadratic Bezier corner fillets
    out: list[list[float]] = [simp[0]]
    for i in range(1, len(simp) - 1):
        p_prev = simp[i - 1]
        p_cur = simp[i]
        p_next = simp[i + 1]

        v1x, v1y = p_cur[0] - p_prev[0], p_cur[1] - p_prev[1]
        v2x, v2y = p_next[0] - p_cur[0], p_next[1] - p_cur[1]
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        if l1 < 0.5 or l2 < 0.5:
            out.append(p_cur)
            continue

        dot = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
        angle_deg = math.degrees(math.acos(dot))
        if angle_deg < 2.5:
            out.append(p_cur)
            continue

        # Adaptive pull-back distance keeping displacement small so vehicles remain centered
        pull = min(fillet_max, l1 * 0.36, l2 * 0.36)
        if pull < 0.4:
            out.append(p_cur)
            continue

        f1 = pull / l1
        f2 = pull / l2
        q0 = [
            p_cur[0] - v1x * f1,
            p_cur[1] - v1y * f1,
            p_cur[2] - (p_cur[2] - p_prev[2]) * f1,
        ]
        q2 = [
            p_cur[0] + v2x * f2,
            p_cur[1] + v2y * f2,
            p_cur[2] + (p_next[2] - p_cur[2]) * f2,
        ]

        # Subdivide Bezier curve cleanly (~1 step per 4 deg of turn, 3..10 steps)
        steps = max(3, min(10, int(round(angle_deg / 4.0))))
        for k in range(steps + 1):
            t = k / steps
            u = 1.0 - t
            bx = u * u * q0[0] + 2.0 * u * t * p_cur[0] + t * t * q2[0]
            by = u * u * q0[1] + 2.0 * u * t * p_cur[1] + t * t * q2[1]
            bz = u * u * q0[2] + 2.0 * u * t * p_cur[2] + t * t * q2[2]
            if math.hypot(bx - out[-1][0], by - out[-1][1]) >= 0.15:
                out.append([bx, by, bz])

    if math.hypot(simp[-1][0] - out[-1][0], simp[-1][1] - out[-1][1]) >= 0.05:
        out.append(simp[-1])
    else:
        out[-1] = simp[-1]

    return [[round(p[0], 2), round(p[1], 2), round(p[2], 2)] for p in out]


def compute_road_centerline(lane_shapes: list[list[list[float]]]) -> list[list[float]]:
    """Compute a single smooth unified carriageway centerline from outer lanes 0 and N-1."""
    if len(lane_shapes) == 1:
        return refine_polyline_3d(lane_shapes[0])

    # Resample rightmost (lane 0) and leftmost (lane N-1) to matching arc-length fractions and average
    l_r = refine_polyline_3d(lane_shapes[0])
    l_l = refine_polyline_3d(lane_shapes[-1])

    def cums(pts: list[list[float]]) -> list[float]:
        c = [0.0]
        for a, b in zip(pts, pts[1:]):
            c.append(c[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        return c

    def sample(pts: list[list[float]], c: list[float], dist: float) -> list[float]:
        tot = c[-1]
        if tot < 1e-6:
            return pts[0]
        d = max(0.0, min(tot, dist))
        for i in range(len(pts) - 1):
            if c[i] <= d <= c[i + 1]:
                seg = c[i + 1] - c[i]
                f = (d - c[i]) / seg if seg > 1e-6 else 0.0
                return [
                    pts[i][0] + f * (pts[i + 1][0] - pts[i][0]),
                    pts[i][1] + f * (pts[i + 1][1] - pts[i][1]),
                    pts[i][2] + f * (pts[i + 1][2] - pts[i][2]),
                ]
        return pts[-1]

    cr = cums(l_r)
    cl = cums(l_l)
    len_r = cr[-1]
    len_l = cl[-1]
    # Collect normalized station fractions from both outer lanes
    fracs: set[float] = {0.0, 1.0}
    if len_r > 1e-6:
        for v in cr:
            fracs.add(round(v / len_r, 4))
    if len_l > 1e-6:
        for v in cl:
            fracs.add(round(v / len_l, 4))

    center: list[list[float]] = []
    for f in sorted(fracs):
        pr = sample(l_r, cr, f * len_r)
        pl = sample(l_l, cl, f * len_l)
        center.append([
            round(0.5 * (pr[0] + pl[0]), 2),
            round(0.5 * (pr[1] + pl[1]), 2),
            round(0.5 * (pr[2] + pl[2]), 2),
        ])
    return refine_polyline_3d(center, eps_xy=0.22)


def export_static_scene() -> tuple[float, float]:
    """Extract 4-level road ribbons, railway, buildings, piers, satellite bounds, and TLS schedule."""
    VIEWER_DATA_DIR.mkdir(parents=True, exist_ok=True)
    net_root = ET.parse(NET_PATH).getroot()
    cx, cy, anchors = compute_center_and_anchors(net_root)

    roads: list[dict] = []
    rails: list[dict] = []
    junctions: list[dict] = []

    # Pre-index non-internal edges by (from, to) to detect undivided bidirectional opposing pairs
    edge_endpoints: dict[str, tuple[str, str]] = {}
    pair_lookup: dict[tuple[str, str], list[str]] = {}
    for edge in net_root.findall("edge"):
        eid = edge.attrib["id"]
        if eid.startswith(":"):
            continue
        fr, to = edge.attrib.get("from", ""), edge.attrib.get("to", "")
        if fr and to:
            edge_endpoints[eid] = (fr, to)
            pair_lookup.setdefault((fr, to), []).append(eid)

    for edge in net_root.findall("edge"):
        eid = edge.attrib["id"]
        is_internal = eid.startswith(":")
        lanes = edge.findall("lane")
        if not lanes:
            continue
        allow = lanes[0].attrib.get("allow", "")
        is_rail = allow == "rail"
        lane_width = float(lanes[0].attrib.get("width", "3.2"))
        n_lanes = len(lanes)

        raw_lane_shapes = [parse_shape_3d(ln.attrib["shape"], cx, cy, decimals=2) for ln in lanes if "shape" in ln.attrib]
        if not raw_lane_shapes:
            continue
        if not any_point_in_box(raw_lane_shapes[0]):
            continue

        all_zs = [p[2] for s in raw_lane_shapes for p in s]
        max_z = max(all_zs)
        min_z = min(all_zs)

        if is_rail:
            if is_internal or eid.startswith("-"):
                continue
            rails.append({
                "id": eid,
                "pts": refine_polyline_3d(raw_lane_shapes[0], eps_xy=0.18, fillet_max=4.0),
                "width": lane_width,
            })
            continue

        # For internal junction connectors: export ONLY elevated (+6m/+14m) and tunnel (-6m) connectors
        # so bridges, ramps & tunnel portals have ZERO gaps; ground junctions are covered by junction patches.
        if is_internal and not (max_z > 0.5 or min_z < -0.5):
            continue

        if min_z < -0.5:
            level = 0  # Underground tunnel (Hầm chui Kim Liên / Kim Đồng)
        elif max_z > 8.0:
            level = 3  # Vành đai 2 trên cao (+14m) & ramps
        elif max_z > 0.5:
            level = 2  # Cầu vượt Ngã tư Vọng (+6m) & NW overpasses
        else:
            level = 1  # Ground roads (0m)

        # Classify QCVN 41 yellow centerline for undivided two-way streets vs median yellow on divided roads
        yellow_center = False
        yellow_partner = False
        if not is_internal and eid in edge_endpoints:
            fr, to = edge_endpoints[eid]
            opp_ids = [oid for oid in pair_lookup.get((to, fr), []) if oid != eid]
            if opp_ids:
                # Draw the yellow centerline once on the canonical edge of the opposing pair
                canonical = min([eid] + opp_ids)
                if eid == canonical:
                    yellow_center = True
                else:
                    yellow_partner = True

        smooth_lanes = [refine_polyline_3d(s, eps_xy=0.28, fillet_max=5.5) for s in raw_lane_shapes]
        centerline = compute_road_centerline(smooth_lanes)
        roads.append({
            "id": eid,
            "name": edge.attrib.get("name", ""),
            "level": level,
            "internal": is_internal,
            "width": round(lane_width, 2),
            "nLanes": n_lanes,
            "yellowCenter": yellow_center,
            "yellowPartner": yellow_partner,
            "center": centerline,
            "lanes": smooth_lanes,
        })

    def _sanitize_junction_polygon(pts2d: list[list[float]]) -> list[list[float]]:
        """Remove micro-duplicate vertices and acute hairpin spikes from SUMO junction polygons."""
        dedup: list[list[float]] = []
        for p in pts2d:
            if not dedup or math.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) >= 0.25:
                dedup.append([p[0], p[1]])
        if len(dedup) >= 2 and math.hypot(dedup[0][0] - dedup[-1][0], dedup[0][1] - dedup[-1][1]) < 0.25:
            dedup.pop()
        if len(dedup) < 4:
            return dedup

        cur = dedup
        for _ in range(3):
            if len(cur) < 4:
                break
            nxt: list[list[float]] = []
            n = len(cur)
            for i in range(n):
                a = cur[(i - 1) % n]
                b = cur[i]
                c = cur[(i + 1) % n]
                v1x, v1y = b[0] - a[0], b[1] - a[1]
                v2x, v2y = c[0] - b[0], c[1] - b[1]
                l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
                if l1 < 0.2 or l2 < 0.2:
                    continue
                dot = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
                if dot < -0.92 and min(l1, l2) < 12.0:
                    continue
                nxt.append(b)
            if len(nxt) == len(cur):
                break
            cur = nxt
        return cur

    for junc in net_root.findall("junction"):
        jtype = junc.attrib.get("type", "")
        if jtype in ("internal", "dead_end") or "shape" not in junc.attrib:
            continue
        pts = parse_shape_3d(junc.attrib["shape"], cx, cy, decimals=2)
        if len(pts) < 3 or not any_point_in_box(pts):
            continue
        clean_pts = _sanitize_junction_polygon([[p[0], p[1]] for p in pts])
        if len(clean_pts) < 3:
            continue
        jz = float(junc.attrib.get("z", "0.0"))
        jlevel = 0 if jz < -0.5 else (3 if jz > 8.0 else (2 if jz > 0.5 else 1))
        junctions.append({
            "id": junc.attrib["id"],
            "type": jtype,
            "level": jlevel,
            "z": round(jz, 2),
            "pts": clean_pts,
        })

    buildings: list[dict] = []
    piers: list[dict] = []
    greens: list[dict] = []
    waters: list[dict] = []

    if POLY_PATH.exists():
        poly_root = ET.parse(POLY_PATH).getroot()
        for poly in poly_root.findall("poly"):
            ptype = poly.attrib.get("type", "")
            pts = parse_shape_3d(poly.attrib["shape"], cx, cy, decimals=1)
            if len(pts) < 3 or not any_point_in_box(pts):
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

    satellite = None
    if DECALS_PATH.exists():
        dec = ET.parse(DECALS_PATH).getroot().find("decal")
        if dec is not None:
            satellite = {
                "file": "../" + dec.attrib["file"],
                "cx": round(float(dec.attrib["centerX"]) - cx, 2),
                "cy": round(float(dec.attrib["centerY"]) - cy, 2),
                "w": round(float(dec.attrib["width"]), 2),
                "h": round(float(dec.attrib["height"]), 2),
            }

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
            "name": "Mạng lưới 5 Nút giao 4 Tầng 3D — Tâm Ngã tư Vọng (Hà Nội)",
            "centerSumo": [round(cx, 2), round(cy, 2)],
            "intersections": anchors,
            "levels": {
                "tunnel": "-6.0 m (Hầm chui Kim Liên & Hầm chui Kim Đồng, 3.50 m/làn)",
                "ground": "0.0 m (Mặt đất 3.20 m/làn + Đường sắt Bắc–Nam)",
                "overpass": "+6.0 m (Cầu vượt Ngã tư Vọng, 3.50 m/làn)",
                "vd2": "+14.0 m (Vành đai 2 trên cao, 3.75 m/làn; cầu dẫn 6.00 m)",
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
    n_int = sum(1 for r in roads if r["internal"])
    print(
        f"Exported smoothed 4-level 5-node scene -> {STATIC_JSON_PATH.name} ({STATIC_JSON_PATH.stat().st_size/1024:.1f} KB): "
        f"{len(roads)} roads (incl. {n_int} elevated/tunnel connectors), {len(rails)} rails, "
        f"{len(junctions)} junctions, {len(buildings)} buildings, {len(piers)} piers."
    )
    print("Intersection local anchors (m from Ngã tư Vọng):", anchors)
    return cx, cy


def export_traffic_replay(cx: float, cy: float, start_t: int, end_t: int) -> None:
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
    print(f"Running SUMO ({start_t}s -> {end_t}s) to record real 4-level 5-node trajectories ...")
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(BASE_DIR))
    if res.returncode != 0:
        print(res.stderr)
        raise RuntimeError(f"SUMO FCD export failed with code {res.returncode}")

    veh_id_map: dict[str, int] = {}
    frames: list[dict] = []

    for _, elem in ET.iterparse(tmp_fcd, events=("end",)):
        if elem.tag != "timestep":
            continue
        t = float(elem.attrib["time"])
        vehs_out: list[list] = []
        counts = [0, 0, 0, 0, 0]
        for v in elem.findall("vehicle"):
            x = float(v.attrib["x"]) - cx
            y = float(v.attrib["y"]) - cy
            if not in_clip_box(x, y):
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
    tunnel_vehs = sum(1 for f in frames for v in f["v"] if v[4] < -1.0)
    print(
        f"Exported real SUMO replay -> {REPLAY_JSON_PATH.name} ({REPLAY_JSON_PATH.stat().st_size/1024/1024:.2f} MB): "
        f"{len(frames)} frames, peak {max_v} simultaneous vehicles, trains in {trains_seen} frames, "
        f"tunnel samples={tunnel_vehs}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export 5-node 4-level SUMO 3D scene & replay for Three.js viewer.")
    parser.add_argument("--start", type=int, default=100, help="Replay start time (default: 100s warm-start).")
    parser.add_argument("--end", type=int, default=360, help="Replay end time (default: 360s = 260s continuous 5-node replay).")
    parser.add_argument("--static-only", action="store_true", help="Only regenerate scene_static.json (skip FCD replay).")
    args = parser.parse_args()

    cx, cy = export_static_scene()
    if not args.static_only:
        export_traffic_replay(cx=cx, cy=cy, start_t=args.start, end_t=args.end)
    print("DONE! 5-node 4-level Viewer 3D data ready.")


if __name__ == "__main__":
    main()
