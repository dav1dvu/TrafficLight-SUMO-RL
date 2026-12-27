"""Build the 3-level 3D SUMO network for Ngã tư Vọng (Đại La - Giải Phóng - Trường Chinh).

This script is 100% isolated inside `extension_ngatuvong/` and does NOT modify any files
in the main thesis project (`net/`, `scenarios/`, `controllers/`, `env/`, `results/`, `latex/`).

Pipeline:
1. Load (or download if missing) raw OSM XML around Ngã tư Vọng (~1.2 km x 1.2 km).
2. Sanitize OSM XML:
   - Remove future/planned `construction` and `proposed` ways (e.g., QL1A 90m, Metro 1/8).
   - Keep arterial/collector road classes (`trunk`, `trunk_link`, `primary`, `primary_link`,
     `secondary`, `secondary_link`, `tertiary`, `tertiary_link`) + `railway=rail`.
   - Fix known OSM tag mismatches (`lanes` vs `turn:lanes` on Giải Phóng / Đại La).
   - Remove `layer=1` from ground-level river bridges (Cầu Phương Liệt, Cầu Nguyễn An Ninh)
     so they stay at z=0.0m, while preserving true multi-level bridges.
3. Convert sanitized OSM -> SUMO plain XML (`netconvert --plain-output-prefix`).
4. Post-process plain XML (`.nod.xml`, `.edg.xml`):
   - Assign smooth, realistic 3D `z` elevations:
     * Level 1 (Ground roads + North-South Railway): z = 0.0 m
     * Level 2 (Cầu vượt Ngã tư Vọng - Giải Phóng N-S): smooth ramp 0.0 -> 6.0 m -> 0.0 m
     * Level 3 (Vành đai 2 trên cao - Trường Chinh / Đại La E-W): z = 14.0 m
     * 4 Vành đai 2 ramps: smooth linear grade 0.0 m <-> 14.0 m along full ramp chain
   - Apply documented lane widths (combining official public specs + explicit thesis conventions):
     * Vành đai 2 trên cao (`trunk`): 3.75 m/lane (official spec: 19 m deck, 4 lanes)
     * 4 nhánh cầu dẫn VĐ2 (`trunk_link`): 6.0 m/lane (official spec: 7 m deck, 1 lane)
     * Cầu vượt Ngã tư Vọng: 3.5 m/lane (official 16 m deck, 4 lanes)
     * Ground roads: 3.2 m/lane (aligned with Thesis II SL2015 --lateral-resolution 0.8)
   - Enforce vehicle class access:
     * VĐ2 trên cao & ramps: cars/buses only (no motorcycles, bicycles, pedestrians)
     * Cầu vượt Ngã tư Vọng: motorized vehicles only (cars, motorcycles, buses)
     * Ground roads: mixed traffic (motorcycles, cars, buses)
     * Railway: rail only (bidirectional single track)
5. Re-compile plain XML -> `extension_ngatuvong/net/ngatuvong_3d.net.xml` with `netconvert`.
6. Generate landscape & 3D urban buildings (`ngatuvong_landscape.poly.xml`) via `polyconvert`
   + custom 3D bridge deck & pier visual polygons for crisp 2D/3D OSG appearance.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import shutil
import subprocess
import sys
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PLAIN_DIR = BASE_DIR / "net" / "plain"
NET_DIR = BASE_DIR / "net"

RAW_OSM_PATH = DATA_DIR / "ngatuvong_raw.osm.xml"
CLEAN_OSM_PATH = DATA_DIR / "ngatuvong_clean.osm.xml"
FINAL_NET_PATH = NET_DIR / "ngatuvong_3d.net.xml"
LANDSCAPE_POLY_PATH = NET_DIR / "ngatuvong_landscape.poly.xml"

# ~1.6 km (E-W) x 1.2 km (N-S) centered on Ngã tư Vọng (20.99780, 105.84130)
# Extended E-W so Vành đai 2 trên cao continues ~200m beyond all 4 ramp merge/diverge points
BBOX = "105.8335,20.9924,105.8490,21.0032"

KEEP_HIGHWAY_TYPES = {
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
}

# Verified OSM way IDs by vertical level (including continuation segments outside 1.2km box)
VD2_MAIN_WAYS = {"1374459652", "1374459653", "1576478101", "1576478102"}

# Ordered from ground (z=0.0) -> elevated (z=14.0), with flag indicating if OSM direction
# goes ground->top (True) or top->ground (False).
VD2_RAMP_CHAINS: list[tuple[str, list[str], bool]] = [
    # West Up-ramp: Ngã Tư Vọng -> Ngã Tư Sở
    ("west_up", ["888441063", "848915390", "1374459656"], True),
    # West Down-ramp: Ngã Tư Sở -> Ngã Tư Vọng (OSM direction is top -> ground)
    ("west_down", ["1374459657", "848915389", "888441064"], False),
    # East Up-ramp: Ngã Tư Vọng -> Cầu Vĩnh Tuy
    ("east_up", ["1075137416", "1075137415", "1374459655"], True),
    # East Down-ramp: Cầu Vĩnh Tuy -> Ngã Tư Vọng (OSM direction is top -> ground)
    ("east_down", ["1374459654", "1075137417", "1075137418"], False),
]

# Cầu vượt Ngã tư Vọng (Giải Phóng N-S overpass) chains: [ramp_start, main_deck, ramp_end]
OVERPASS_CHAINS: list[tuple[str, list[str]]] = [
    ("overpass_sb", ["965574225", "178102535", "965574224"]),
    ("overpass_nb", ["965574223", "178102544", "965574226"]),
]

OVERPASS_ALL_WAYS = {wid for _, chain in OVERPASS_CHAINS for wid in chain}
VD2_RAMP_ALL_WAYS = {wid for _, chain, _ in VD2_RAMP_CHAINS for wid in chain}

Z_GROUND = 0.0
Z_OVERPASS = 6.0  # 4.5m underpass clearance + ~1.5m deck structure
Z_VD2 = 14.0  # clears 6.0m overpass + 5.0m maxheight + ~3.0m box girder
OVERPASS_RAMP_LEN = 145.0  # smooth ~4.1% grade at each end of the ~680m overpass

WIDTH_GROUND = 3.2
WIDTH_OVERPASS = 3.5
WIDTH_VD2_MAIN = 3.75
WIDTH_VD2_RAMP = 6.0


def find_sumo_tool(name: str) -> str:
    """Locate a SUMO binary on PATH or under SUMO_HOME/bin."""
    exe = shutil.which(name)
    if exe:
        return exe
    sumo_home = os.environ.get("SUMO_HOME")
    if sumo_home:
        candidate = Path(sumo_home) / "bin" / f"{name}.exe"
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(f"SUMO binary not found: {name}")


def ensure_raw_osm(force_download: bool = False) -> Path:
    """Ensure the raw OSM extract is present on disk."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_OSM_PATH.exists() and not force_download:
        return RAW_OSM_PATH
    url = f"https://api.openstreetmap.org/api/0.6/map?bbox={BBOX}"
    print(f"[1/6] Downloading OSM data from {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "AntigravitySUMOExtension/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        RAW_OSM_PATH.write_bytes(resp.read())
    return RAW_OSM_PATH


def sanitize_osm(raw_path: Path, clean_path: Path) -> None:
    """Filter OSM XML to arterial/collector roads + active railway and fix tag issues."""
    print(f"[2/6] Sanitizing OSM XML -> {clean_path.name} ...")
    tree = ET.parse(raw_path)
    root = tree.getroot()

    kept_way_ids: set[str] = set()
    kept_node_ids: set[str] = set()
    ways_to_remove: list[ET.Element] = []

    for way in root.findall("way"):
        wid = way.attrib["id"]
        tag_elems = {t.attrib["k"]: t for t in way.findall("tag")}
        hw = tag_elems["highway"].attrib["v"] if "highway" in tag_elems else ""
        rw = tag_elems["railway"].attrib["v"] if "railway" in tag_elems else ""

        keep = (hw in KEEP_HIGHWAY_TYPES) or (rw == "rail")
        if not keep:
            ways_to_remove.append(way)
            continue

        # Fix documented OSM tag inconsistencies
        if wid == "708920948":
            tag_elems["lanes"].attrib["v"] = "2"
        elif wid == "711379740":
            tag_elems["lanes"].attrib["v"] = "2"
        elif wid == "1552573213":
            tag_elems["lanes"].attrib["v"] = "2"
        elif wid == "1077390705" and "turn:lanes" in tag_elems:
            tag_elems["turn:lanes"].attrib["v"] = "left|through|through|through"

        # Detect all Vành đai 2 elevated main trunk ways dynamically (including segments in expanded bbox)
        if hw == "trunk" and tag_elems.get("bridge") is not None and tag_elems["bridge"].attrib["v"] == "yes":
            VD2_MAIN_WAYS.add(wid)

        # Keep ground-level stream bridges at layer=0 so they don't pop up in 3D
        if wid not in VD2_MAIN_WAYS and wid not in VD2_RAMP_ALL_WAYS and wid not in OVERPASS_ALL_WAYS:
            if "layer" in tag_elems:
                way.remove(tag_elems["layer"])
            if "bridge" in tag_elems:
                way.remove(tag_elems["bridge"])

        # Make the North-South single-track railway cleanly bidirectional in SUMO
        if rw == "rail":
            if "oneway" in tag_elems:
                tag_elems["oneway"].attrib["v"] = "no"
            else:
                ET.SubElement(way, "tag", k="oneway", v="no")

        # Keep VĐ2 ramps and viaduct cleanly tagged for vehicle access
        if wid in VD2_MAIN_WAYS or wid in VD2_RAMP_ALL_WAYS:
            for k, v in [("motorcycle", "no"), ("moped", "no"), ("bicycle", "no"), ("foot", "no")]:
                if k in tag_elems:
                    tag_elems[k].attrib["v"] = v
                else:
                    ET.SubElement(way, "tag", k=k, v=v)

        kept_way_ids.add(wid)
        for nd in way.findall("nd"):
            kept_node_ids.add(nd.attrib["ref"])

    for way in ways_to_remove:
        root.remove(way)

    # Filter relations: keep turn restrictions referencing kept ways only
    rels_to_remove: list[ET.Element] = []
    for rel in root.findall("relation"):
        rel_tags = {t.attrib["k"]: t.attrib["v"] for t in rel.findall("tag")}
        if rel_tags.get("type") != "restriction":
            rels_to_remove.append(rel)
            continue
        members = rel.findall("member")
        valid = True
        for m in members:
            if m.attrib["type"] == "way" and m.attrib["ref"] not in kept_way_ids:
                valid = False
                break
            if m.attrib["type"] == "node" and m.attrib["ref"] not in kept_node_ids:
                valid = False
                break
        if not valid:
            rels_to_remove.append(rel)
    for rel in rels_to_remove:
        root.remove(rel)

    # Remove unreferenced nodes
    for node in list(root.findall("node")):
        if node.attrib["id"] not in kept_node_ids:
            root.remove(node)

    tree.write(clean_path, encoding="utf-8", xml_declaration=True)
    print(f"      Kept {len(kept_way_ids)} road/rail ways and {len(kept_node_ids)} nodes.")


def osm_way_id_from_edge_id(edge_id: str) -> str:
    """Extract the base OSM way ID from a SUMO edge ID (e.g. '-178102535#0' -> '178102535')."""
    base = edge_id.lstrip("-")
    return base.split("#", 1)[0]


def parse_shape_2d(shape_str: str) -> list[tuple[float, float]]:
    """Parse a SUMO shape attribute into a list of (x, y) tuples."""
    pts: list[tuple[float, float]] = []
    for token in shape_str.strip().split():
        parts = token.split(",")
        pts.append((float(parts[0]), float(parts[1])))
    return pts


def format_shape_3d(pts: list[tuple[float, float, float]]) -> str:
    """Format a list of (x, y, z) tuples into a SUMO 3D shape string."""
    return " ".join(f"{x:.2f},{y:.2f},{z:.2f}" for x, y, z in pts)


def polyline_cum_lengths(pts: list[tuple[float, float]]) -> list[float]:
    """Return cumulative Euclidean 2D arc lengths along a polyline."""
    cum = [0.0]
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        cum.append(cum[-1] + math.hypot(x2 - x1, y2 - y1))
    return cum


def densify_polyline(pts: list[tuple[float, float]], max_step: float = 15.0) -> list[tuple[float, float]]:
    """Subdivide long straight segments so 3D vertical curves (bridges/ramps) are smooth."""
    if len(pts) < 2:
        return pts
    out: list[tuple[float, float]] = [pts[0]]
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        seg_len = math.hypot(x2 - x1, y2 - y1)
        if seg_len > max_step:
            n_sub = int(math.ceil(seg_len / max_step))
            for k in range(1, n_sub):
                f = k / n_sub
                out.append((x1 + f * (x2 - x1), y1 + f * (y2 - y1)))
        out.append((x2, y2))
    return out


def extract_plain_xml(clean_osm: Path) -> Path:
    """Run netconvert on sanitized OSM to produce plain XML files."""
    PLAIN_DIR.mkdir(parents=True, exist_ok=True)
    NET_DIR.mkdir(parents=True, exist_ok=True)
    prefix = PLAIN_DIR / "ngatuvong"
    netconvert = find_sumo_tool("netconvert")
    sumo_home = Path(os.environ["SUMO_HOME"])
    typemap = sumo_home / "data" / "typemap" / "osmNetconvert.typ.xml"

    cmd = [
        netconvert,
        "--osm-files", str(clean_osm),
        "--type-files", str(typemap),
        "--plain-output-prefix", str(prefix),
        "--output-file", str(PLAIN_DIR / "stage1_raw.net.xml"),
        "--geometry.remove",
        "--ramps.guess",
        "--junctions.join",
        "--junctions.join-dist", "12",
        "--tls.guess-signals",
        "--tls.discard-simple",
        "--tls.join",
        "--tls.join-dist", "25",
        "--tls.default-type", "static",
        "--osm.turn-lanes",
        "--railway.topology.repair",
        "--railway.topology.all-bidi",
        "--no-warnings",
    ]
    print("[3/6] Running netconvert (Stage 1: OSM -> plain XML) ...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr)
        raise RuntimeError(f"netconvert Stage 1 failed with code {res.returncode}")
    return prefix


def apply_3d_elevation_and_specs(prefix: Path) -> None:
    """Inject exact 3-level z elevations, lane widths, and vehicle access rules into plain XML."""
    print("[4/6] Applying exact 3D elevation profiles, lane widths, and access rules ...")
    nod_path = Path(f"{prefix}.nod.xml")
    edg_path = Path(f"{prefix}.edg.xml")

    nod_tree = ET.parse(nod_path)
    nod_root = nod_tree.getroot()
    edg_tree = ET.parse(edg_path)
    edg_root = edg_tree.getroot()

    node_xy: dict[str, tuple[float, float]] = {}
    node_elems: dict[str, ET.Element] = {}
    for n in nod_root.findall("node"):
        nid = n.attrib["id"]
        node_xy[nid] = (float(n.attrib["x"]), float(n.attrib["y"]))
        node_elems[nid] = n
        n.attrib["z"] = f"{Z_GROUND:.2f}"

    # Group edges by base OSM way id
    edges_by_way: dict[str, list[ET.Element]] = {}
    for e in edg_root.findall("edge"):
        wid = osm_way_id_from_edge_id(e.attrib["id"])
        edges_by_way.setdefault(wid, []).append(e)

    def get_edge_pts(edge: ET.Element) -> list[tuple[float, float]]:
        if "shape" in edge.attrib and edge.attrib["shape"].strip():
            return parse_shape_2d(edge.attrib["shape"])
        return [node_xy[edge.attrib["from"]], node_xy[edge.attrib["to"]]]

    def order_chain_edges(way_ids: list[str]) -> list[ET.Element]:
        """Collect all plain edges belonging to an ordered list of OSM way IDs, sorted by topology."""
        chain_edges: list[ET.Element] = []
        for wid in way_ids:
            sub = [e for e in edges_by_way.get(wid, []) if not e.attrib["id"].startswith("-")]
            if not sub:
                sub = edges_by_way.get(wid, [])
            # Sort sub-edges `#0`, `#1`, ... by suffix number
            def seg_key(el: ET.Element) -> int:
                eid = el.attrib["id"]
                return int(eid.split("#")[1]) if "#" in eid else 0
            chain_edges.extend(sorted(sub, key=seg_key))
        return chain_edges

    # 1. Level 3: Vành đai 2 main viaduct -> flat Z_VD2 (14.0 m)
    vd2_nodes: set[str] = set()
    for wid in VD2_MAIN_WAYS:
        for e in edges_by_way.get(wid, []):
            pts2d = get_edge_pts(e)
            e.attrib["shape"] = format_shape_3d([(x, y, Z_VD2) for x, y in pts2d])
            vd2_nodes.add(e.attrib["from"])
            vd2_nodes.add(e.attrib["to"])
    for nid in vd2_nodes:
        if nid in node_elems:
            node_elems[nid].attrib["z"] = f"{Z_VD2:.2f}"

    # 2. Level 3 Ramps: smooth linear z from 0.0 m <-> 14.0 m along full ramp chain
    for ramp_name, way_ids, goes_up in VD2_RAMP_CHAINS:
        chain = order_chain_edges(way_ids)
        if not chain:
            print(f"      WARNING: empty ramp chain for {ramp_name}")
            continue
        edge_pts_list = [densify_polyline(get_edge_pts(e), max_step=15.0) for e in chain]
        edge_lens = [polyline_cum_lengths(pts)[-1] for pts in edge_pts_list]
        total_len = sum(edge_lens)
        if total_len <= 0:
            continue

        offset = 0.0
        for e, pts2d, elen in zip(chain, edge_pts_list, edge_lens):
            cums = polyline_cum_lengths(pts2d)
            pts3d: list[tuple[float, float, float]] = []
            for (x, y), s in zip(pts2d, cums):
                frac = (offset + s) / total_len
                # Smooth S-curve ease at ramp ends for realistic vertical transition
                smooth = 3 * frac * frac - 2 * frac * frac * frac
                z = (Z_VD2 * smooth) if goes_up else (Z_VD2 * (1.0 - smooth))
                pts3d.append((x, y, z))
            e.attrib["shape"] = format_shape_3d(pts3d)
            if e.attrib["from"] in node_elems:
                node_elems[e.attrib["from"]].attrib["z"] = f"{pts3d[0][2]:.2f}"
            if e.attrib["to"] in node_elems:
                node_elems[e.attrib["to"]].attrib["z"] = f"{pts3d[-1][2]:.2f}"
            offset += elen
        print(f"      Ramp {ramp_name}: {len(chain)} edges, total length={total_len:.1f}m, z={0.0 if goes_up else Z_VD2}->{Z_VD2 if goes_up else 0.0}m")

    # 3. Level 2: Cầu vượt Ngã tư Vọng -> smooth rise over OVERPASS_RAMP_LEN at each end, flat Z_OVERPASS (6.0 m) in center
    for op_name, way_ids in OVERPASS_CHAINS:
        chain = order_chain_edges(way_ids)
        if not chain:
            print(f"      WARNING: empty overpass chain for {op_name}")
            continue
        edge_pts_list = [densify_polyline(get_edge_pts(e), max_step=15.0) for e in chain]
        edge_lens = [polyline_cum_lengths(pts)[-1] for pts in edge_pts_list]
        total_len = sum(edge_lens)
        ramp_len = min(OVERPASS_RAMP_LEN, total_len * 0.35)

        offset = 0.0
        for e, pts2d, elen in zip(chain, edge_pts_list, edge_lens):
            cums = polyline_cum_lengths(pts2d)
            pts3d = []
            for (x, y), s in zip(pts2d, cums):
                d = offset + s
                if d < ramp_len:
                    f = d / ramp_len
                    z = Z_OVERPASS * (3 * f * f - 2 * f * f * f)
                elif d > total_len - ramp_len:
                    f = (total_len - d) / ramp_len
                    z = Z_OVERPASS * (3 * f * f - 2 * f * f * f)
                else:
                    z = Z_OVERPASS
                pts3d.append((x, y, z))
            e.attrib["shape"] = format_shape_3d(pts3d)
            if e.attrib["from"] in node_elems:
                node_elems[e.attrib["from"]].attrib["z"] = f"{pts3d[0][2]:.2f}"
            if e.attrib["to"] in node_elems:
                node_elems[e.attrib["to"]].attrib["z"] = f"{pts3d[-1][2]:.2f}"
            offset += elen
        print(f"      Overpass {op_name}: {len(chain)} edges, total length={total_len:.1f}m, peak z={Z_OVERPASS}m")

    # 4. Apply lane widths, speeds, and vehicle class permissions across all edges
    counts = {"vd2_main": 0, "vd2_ramp": 0, "overpass": 0, "rail": 0, "ground": 0}
    for e in edg_root.findall("edge"):
        wid = osm_way_id_from_edge_id(e.attrib["id"])
        etype = e.attrib.get("type", "")
        is_rail = "rail" in etype or e.attrib.get("allow") == "rail"

        if is_rail:
            e.attrib["width"] = "3.0"
            e.attrib["speed"] = "16.67"  # 60 km/h urban railway approach speed
            e.attrib["allow"] = "rail"
            e.attrib.pop("disallow", None)
            pts2d = get_edge_pts(e)
            e.attrib["shape"] = format_shape_3d([(x, y, Z_GROUND) for x, y in pts2d])
            counts["rail"] += 1
            continue

        if wid in VD2_MAIN_WAYS:
            e.attrib["width"] = f"{WIDTH_VD2_MAIN:.2f}"
            e.attrib["speed"] = "22.22"  # 80 km/h
            e.attrib["allow"] = "passenger bus"
            e.attrib.pop("disallow", None)
            counts["vd2_main"] += 1
        elif wid in VD2_RAMP_ALL_WAYS:
            e.attrib["width"] = f"{WIDTH_VD2_RAMP:.2f}"
            e.attrib["speed"] = "16.67"  # 60 km/h
            e.attrib["allow"] = "passenger bus"
            e.attrib.pop("disallow", None)
            counts["vd2_ramp"] += 1
        elif wid in OVERPASS_ALL_WAYS:
            e.attrib["width"] = f"{WIDTH_OVERPASS:.2f}"
            e.attrib["speed"] = "16.67"  # 60 km/h
            e.attrib["allow"] = "passenger motorcycle bus"
            e.attrib.pop("disallow", None)
            counts["overpass"] += 1
        else:
            e.attrib["width"] = f"{WIDTH_GROUND:.2f}"
            e.attrib["allow"] = "passenger motorcycle bus"
            e.attrib.pop("disallow", None)
            # Ensure explicit z=0.0 on ground edges
            pts2d = get_edge_pts(e)
            e.attrib["shape"] = format_shape_3d([(x, y, Z_GROUND) for x, y in pts2d])
            counts["ground"] += 1

        # Remove per-lane overrides that contradict edge width/access
        for lane in e.findall("lane"):
            lane.attrib["width"] = e.attrib["width"]
            lane.attrib["allow"] = e.attrib["allow"]
            lane.attrib.pop("disallow", None)

    # Ensure ground-level railway crossings stay at z=0.0, and promote the twin Ngã tư Vọng
    # central ground junctions (Giải Phóng SB/NB x Trường Chinh/Đại La) to a joined traffic light.
    ntv_tls_nodes: list[str] = []
    for n in nod_root.findall("node"):
        if n.attrib.get("type") == "rail_crossing":
            n.attrib["z"] = f"{Z_GROUND:.2f}"
        nid = n.attrib["id"]
        # Both central ground junctions at Ngã tư Vọng come from OSM nodes 5689263056/5689263057/5689263058/8432307741
        if any(tok in nid for tok in ("5689263056", "5689263057", "5689263058", "8432307741")):
            n.attrib["type"] = "traffic_light"
            n.attrib["tl"] = "TLS_NGATUVONG"
            n.attrib["tlType"] = "static"
            ntv_tls_nodes.append(nid)
    print(f"      Assigned coordinated TLS_NGATUVONG to central ground junctions: {ntv_tls_nodes}")

    nod_tree.write(nod_path, encoding="utf-8", xml_declaration=True)
    edg_tree.write(edg_path, encoding="utf-8", xml_declaration=True)
    print(f"      Classified edges: {counts}")


def compile_final_net(prefix: Path) -> None:
    """Compile the post-processed 3D plain XML back into a clean SUMO .net.xml."""
    netconvert = find_sumo_tool("netconvert")
    cmd = [
        netconvert,
        "--node-files", f"{prefix}.nod.xml",
        "--edge-files", f"{prefix}.edg.xml",
        "--connection-files", f"{prefix}.con.xml",
        "--tllogic-files", f"{prefix}.tll.xml",
        "--output-file", str(FINAL_NET_PATH),
        "--tls.default-type", "static",
        "--no-warnings",
    ]
    print(f"[5/6] Compiling final 3D network -> {FINAL_NET_PATH.name} ...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr)
        raise RuntimeError(f"netconvert Stage 2 failed with code {res.returncode}")

    # Quick sanity report on final network
    root = ET.parse(FINAL_NET_PATH).getroot()
    edges = [e for e in root.findall("edge") if not e.attrib["id"].startswith(":")]
    juncs = [j for j in root.findall("junction") if j.attrib.get("type") != "internal"]
    tls = root.findall("tlLogic")
    zs = [float(j.attrib.get("z", "0")) for j in juncs]
    rail_x = [j for j in juncs if j.attrib.get("type") == "rail_crossing"]
    print(
        f"      Final network OK: {len(edges)} edges, {len(juncs)} junctions "
        f"({len(tls)} TLS, {len(rail_x)} rail crossings), z range=[{min(zs):.1f}m, {max(zs):.1f}m]"
    )


def _extract_osm_building_heights(raw_osm: Path) -> dict[str, float]:
    """Read OSM building height or building:levels tags to assign realistic 3D extrusions."""
    root = ET.parse(raw_osm).getroot()
    heights: dict[str, float] = {}
    for elem in list(root.findall("way")) + list(root.findall("relation")):
        tags = {t.attrib["k"]: t.attrib["v"] for t in elem.findall("tag")}
        if "building" not in tags:
            continue
        eid = elem.attrib["id"]
        h: float | None = None
        if "height" in tags:
            raw_h = tags["height"].lower().replace("m", "").strip()
            try:
                h = max(3.5, min(120.0, float(raw_h)))
            except ValueError:
                h = None
        if h is None and "building:levels" in tags:
            try:
                levels = float(tags["building:levels"].split(";")[0].strip())
                h = max(3.5, min(120.0, levels * 3.5))
            except ValueError:
                h = None
        if h is not None:
            heights[eid] = h
    return heights


def _default_building_height(ptype: str, pid: str) -> float:
    """Deterministic realistic Hanoi urban building height when OSM omits levels."""
    if "hospital" in ptype or "university" in ptype or "college" in ptype:
        return 22.0
    if "apartments" in ptype or "residential" in ptype:
        return 24.0
    if "commercial" in ptype or "office" in ptype or "retail" in ptype or "hotel" in ptype:
        return 18.0
    if "school" in ptype or "government" in ptype or "public" in ptype:
        return 16.0
    # Subtle deterministic variation (9.5m - 15.5m) for Hanoi shophouses so 3D skyline looks natural
    bucket = sum(ord(ch) for ch in pid) % 5
    return 9.5 + bucket * 1.5


def _generate_bridge_piers(final_net: Path) -> list[ET.Element]:
    """Generate 3D concrete piers along the medians of Cầu vượt Ngã tư Vọng & Vành đai 2."""
    net_root = ET.parse(final_net).getroot()
    edges = {e.attrib["id"]: e for e in net_root.findall("edge") if not e.attrib["id"].startswith(":")}
    piers: list[ET.Element] = []

    def add_pier_poly(pid: str, cx: float, cy: float, half_w: float, half_l: float, angle_rad: float, height: float) -> None:
        ca, sa = math.cos(angle_rad), math.sin(angle_rad)
        corners = [(-half_l, -half_w), (half_l, -half_w), (half_l, half_w), (-half_l, half_w)]
        pts = [(cx + dx * ca - dy * sa, cy + dx * sa + dy * ca) for dx, dy in corners]
        pts.append(pts[0])
        shape_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        piers.append(
            ET.Element(
                "poly",
                {
                    "id": pid,
                    "type": "bridge.pier",
                    "color": "155,158,162",
                    "fill": "1",
                    "layer": "0.2",
                    "height": f"{height:.2f}",
                    "shape": shape_str,
                },
            )
        )

    # Sample piers along the median between opposing elevated viaduct lanes
    center_x, center_y = 1516.0, 1173.0
    # Vành đai 2 trên cao piers (height 13.4m, offset +4.6m to median from EB viaduct 1374459653)
    if "1374459653" in edges:
        lane = edges["1374459653"].find("lane")
        if lane is not None and "shape" in lane.attrib:
            pts = parse_shape_2d(lane.attrib["shape"])
            cums = polyline_cum_lengths(pts)
            total = cums[-1]
            s = 30.0
            idx = 0
            while s < total - 30.0:
                # Find segment containing s
                for i in range(len(pts) - 1):
                    if cums[i] <= s <= cums[i + 1] and cums[i + 1] > cums[i]:
                        f = (s - cums[i]) / (cums[i + 1] - cums[i])
                        x = pts[i][0] + f * (pts[i + 1][0] - pts[i][0])
                        y = pts[i][1] + f * (pts[i + 1][1] - pts[i][1])
                        ang = math.atan2(pts[i + 1][1] - pts[i][1], pts[i + 1][0] - pts[i][0])
                        # Offset left (+4.6m) into viaduct central median
                        mx = x - 4.6 * math.sin(ang)
                        my = y + 4.6 * math.cos(ang)
                        # Skip piers right inside the Giải Phóng crossing box (clear 90m cantilever span!)
                        if math.hypot(mx - center_x, my - center_y) > 48.0:
                            add_pier_poly(f"pier_vd2_{idx:02d}", mx, my, half_w=1.2, half_l=2.0, angle_rad=ang, height=13.4)
                            idx += 1
                        break
                s += 42.0

    # Cầu vượt Ngã tư Vọng piers (height 5.5m, offset +5.6m to median from SB deck 965574225)
    if "965574225" in edges:
        lane = edges["965574225"].find("lane")
        if lane is not None and "shape" in lane.attrib:
            pts = parse_shape_2d(lane.attrib["shape"])
            cums = polyline_cum_lengths(pts)
            total = cums[-1]
            s = 135.0
            idx = 0
            while s < total - 60.0:
                for i in range(len(pts) - 1):
                    if cums[i] <= s <= cums[i + 1] and cums[i + 1] > cums[i]:
                        f = (s - cums[i]) / (cums[i + 1] - cums[i])
                        x = pts[i][0] + f * (pts[i + 1][0] - pts[i][0])
                        y = pts[i][1] + f * (pts[i + 1][1] - pts[i][1])
                        ang = math.atan2(pts[i + 1][1] - pts[i][1], pts[i + 1][0] - pts[i][0])
                        mx = x - 5.6 * math.sin(ang)
                        my = y + 5.6 * math.cos(ang)
                        # Leave wide open span over Trường Chinh - Đại La roadway underpass
                        if math.hypot(mx - center_x, my - center_y) > 32.0:
                            add_pier_poly(f"pier_overpass_{idx:02d}", mx, my, half_w=1.0, half_l=1.4, angle_rad=ang, height=5.5)
                            idx += 1
                        break
                s += 36.0

    return piers


def build_landscape_polygons(raw_osm: Path, final_net: Path) -> None:
    """Extract OSM buildings (with 3D heights), parks, water, and 3D bridge piers."""
    polyconvert = find_sumo_tool("polyconvert")
    sumo_home = Path(os.environ["SUMO_HOME"])
    typemap = sumo_home / "data" / "typemap" / "osmPolyconvert.typ.xml"

    cmd = [
        polyconvert,
        "--net-file", str(final_net),
        "--osm-files", str(raw_osm),
        "--type-file", str(typemap),
        "--output-file", str(LANDSCAPE_POLY_PATH),
        "--osm.keep-full-type",
        "--no-warnings",
    ]
    print(f"[6/6] Generating OSM 3D buildings, landscape & bridge piers -> {LANDSCAPE_POLY_PATH.name} ...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr)
        raise RuntimeError(f"polyconvert failed with code {res.returncode}")

    osm_heights = _extract_osm_building_heights(raw_osm)
    tree = ET.parse(LANDSCAPE_POLY_PATH)
    root = tree.getroot()
    poly_count = 0
    bldg_count = 0
    real_h_count = 0
    for poly in list(root.findall("poly")):
        ptype = poly.attrib.get("type", "")
        pid = poly.attrib.get("id", "")
        if (
            "man_made.bridge" in ptype
            or "bridge" in ptype
            or ptype.startswith("landuse.")
            or ptype.startswith("amenity.")
        ):
            root.remove(poly)
            continue
        if ptype.startswith("building"):
            poly.attrib["color"] = "216,207,194"
            poly.attrib["layer"] = "0.5"
            base_id = pid.split("#")[0]
            if base_id in osm_heights:
                h = osm_heights[base_id]
                real_h_count += 1
            else:
                h = _default_building_height(ptype, pid)
            poly.attrib["height"] = f"{h:.1f}"
            bldg_count += 1
        elif "water" in ptype or "river" in ptype or "stream" in ptype:
            poly.attrib["color"] = "85,150,200"
            poly.attrib["layer"] = "-1.5"
        elif "park" in ptype or "grass" in ptype or "wood" in ptype or "garden" in ptype or "leisure" in ptype:
            poly.attrib["color"] = "116,174,112"
            poly.attrib["layer"] = "-1.0"
        poly_count += 1

    piers = _generate_bridge_piers(final_net)
    for pier in piers:
        root.append(pier)

    tree.write(LANDSCAPE_POLY_PATH, encoding="utf-8", xml_declaration=True)
    print(
        f"      Landscape OK: {poly_count} polygons ({bldg_count} 3D buildings, "
        f"{real_h_count} with OSM levels/height) + {len(piers)} 3D bridge piers."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 3-level 3D SUMO network for Ngã tư Vọng.")
    parser.add_argument("--redownload", action="store_true", help="Re-download raw OSM extract.")
    args = parser.parse_args()

    raw_osm = ensure_raw_osm(force_download=args.redownload)
    sanitize_osm(raw_osm, CLEAN_OSM_PATH)
    prefix = extract_plain_xml(CLEAN_OSM_PATH)
    apply_3d_elevation_and_specs(prefix)
    compile_final_net(prefix)
    build_landscape_polygons(raw_osm, FINAL_NET_PATH)
    print("\nDONE! Built 3-level 3D Ngã tư Vọng SUMO network successfully.")


if __name__ == "__main__":
    main()
