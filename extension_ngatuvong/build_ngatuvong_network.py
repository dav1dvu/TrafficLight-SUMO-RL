"""Build the 4-level 3D 5-intersection SUMO network centered on Ngã tư Vọng (Hanoi).

This script is 100% isolated inside `extension_ngatuvong/` and does NOT modify any files
in the main thesis project (`net/`, `scenarios/`, `controllers/`, `env/`, `results/`, `latex/`).

5 Intersections Covered (~2.6 km E-W x 3.4 km N-S, UTM Zone 48N WGS84):
  - Center: Ngã tư Vọng (Giải Phóng - Trường Chinh - Đại La) — 3 levels (0m / +6m / +14m)
  - West (Front): Trường Chinh - Lê Trọng Tấn - Tôn Thất Tùng — 2 levels (0m / +14m VĐ2)
  - East (Back): Đại La - Trần Đại Nghĩa — 2 levels (0m / +14m VĐ2)
  - North (Right): Nút giao Kim Liên (Giải Phóng - Đại Cồ Việt - Lê Duẩn - Xã Đàn) — 2 levels (-6m tunnel / 0m)
  - South (Left): Nút giao Kim Đồng (Giải Phóng - Kim Đồng - Định Công, VĐ2.5) — 2 levels (-6m tunnel / 0m)

Pipeline:
1. Load (or download via Overpass API if missing) raw OSM XML covering all 5 intersections.
2. Sanitize OSM XML:
   - Keep arterial/collector road classes (`trunk`, `trunk_link`, `primary`, `primary_link`,
     `secondary`, `secondary_link`, `tertiary`, `tertiary_link`) + main North-South railway (`usage=main`).
   - Preserve underground tunnel layers (`Hầm chui Kim Liên`, `Hầm chui Kim Đồng - Giải Phóng`)
     and elevated bridges (`Vành đai 2`, `Cầu vượt Ngã tư Vọng`, NW overpasses).
   - Remove `layer=1`/`bridge=yes` from ground-level river bridges so they stay flat at z=0.0m.
   - Preserve verified OSM turn restrictions (`no_left_turn`, `no_u_turn`, etc.).
3. Convert sanitized OSM -> SUMO plain XML (`netconvert --plain-output-prefix`).
4. Post-process plain XML (`.nod.xml`, `.edg.xml`):
   - Assign smooth, realistic 4-level 3D `z` elevations:
     * Level 0 (Underpasses: Hầm chui Kim Liên & Hầm chui Kim Đồng): smooth ramp 0.0 -> -6.0 m -> 0.0 m
     * Level 1 (Ground roads + North-South Railway): z = 0.0 m
     * Level 2 (Cầu vượt Ngã tư Vọng & NW overpasses): smooth ramp 0.0 -> +6.0 m -> 0.0 m
     * Level 3 (Vành đai 2 trên cao): z = +14.0 m + 6 ramps smoothly grading 0.0 m <-> +14.0 m
   - Apply documented lane widths & vehicle class permissions.
5. Re-compile plain XML -> `extension_ngatuvong/net/ngatuvong_3d.net.xml` with `netconvert`.
6. Generate landscape, 3D urban buildings & 3D concrete piers (`ngatuvong_landscape.poly.xml`).
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import urllib.parse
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

# ~2.57 km (E-W) x 3.41 km (N-S) covering all 5 intersections with ~350m boundary buffers
BBOX_WEST = 105.8245
BBOX_SOUTH = 20.9803
BBOX_EAST = 105.8492
BBOX_NORTH = 21.0110

# Key real-world intersection centers (WGS84 lon, lat) for pier clearance & camera anchors
INTERSECTION_COORDS_WGS84: dict[str, tuple[float, float]] = {
    "ngatuvong": (105.84130, 20.99780),
    "truongchinh_ltt_ttt": (105.82867, 21.00075),
    "daila_trandainghia": (105.84575, 20.99665),
    "kimlien": (105.84142, 21.00770),
    "kimdong": (105.84142, 20.98370),
}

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

# Level 3: Vành đai 2 elevated main trunk ways (also dynamically extended during sanitize)
VD2_MAIN_WAYS: set[str] = {
    "761985293",
    "856460790",
    "856460791",
    "856460792",
    "1374459652",
    "1374459653",
    "1576478101",
    "1576478102",
}

# Level 3 <-> 1: Vành đai 2 ramps (ordered along OSM flow; flag=True means ground->top, False means top->ground)
VD2_RAMP_CHAINS: list[tuple[str, list[str], bool]] = [
    # Ngã tư Vọng West Up-ramp: Ngã Tư Vọng -> Ngã Tư Sở
    ("ntv_west_up", ["888441063", "848915390", "1374459656"], True),
    # Ngã tư Vọng West Down-ramp: Ngã Tư Sở -> Ngã Tư Vọng
    ("ntv_west_down", ["1374459657", "848915389", "888441064"], False),
    # Ngã tư Vọng East Up-ramp: Ngã Tư Vọng -> Cầu Vĩnh Tuy
    ("ntv_east_up", ["1075137416", "1075137415", "1374459655"], True),
    # Ngã tư Vọng East Down-ramp: Cầu Vĩnh Tuy -> Ngã Tư Vọng
    ("ntv_east_down", ["1374459654", "1075137417", "1075137418"], False),
    # Ngã Tư Sở Eastbound Up-ramp (west of Lê Trọng Tấn -> VĐ2 EB)
    ("nts_up_eb", ["761985292"], True),
    # Ngã Tư Sở Westbound Down-ramp (VĐ2 WB -> west of Lê Trọng Tấn)
    ("nts_down_wb", ["856460789"], False),
]

# Level 2: Overpasses (smooth rise 0 -> Z_OVERPASS -> 0)
OVERPASS_CHAINS: list[tuple[str, list[str], float]] = [
    ("ntv_overpass_sb", ["965574225", "178102535", "965574224"], 6.0),
    ("ntv_overpass_nb", ["965574223", "178102544", "965574226"], 6.0),
    # Secondary NW corner overpasses present in the expanded rectangular OSM extract
    ("chuaboc_pnt_overpass", ["1576478655", "1107122299"], 5.5),
    ("tayson_overpass", ["164211345"], 5.5),
]

# Level 0: Underground tunnels (ramp_down -> closed_box at z=-6.0m -> ramp_up)
# Each tuple: (name, ramp_down_ways, box_ways, ramp_up_ways)
TUNNEL_CHAINS: list[tuple[str, list[str], list[str], list[str]]] = [
    # Hầm chui Kim Liên (Vành đai 1: Xã Đàn <-> Đại Cồ Việt, 140m closed box + open troughs)
    ("kimlien_eb", ["38095070"], ["37862082"], ["163843403"]),
    ("kimlien_wb", ["37862085"], ["163843395"], ["709360971"]),
    # Hầm chui Kim Đồng - Giải Phóng (Vành đai 2.5: Kim Đồng <-> Định Công, 140m closed box + open troughs)
    ("kimdong_wb", ["1289419264"], ["1102892139"], ["1289419267", "1576477380"]),
    ("kimdong_eb", ["1289419266"], ["1102892141"], ["1102892137"]),
]

OVERPASS_ALL_WAYS: set[str] = {wid for _, chain, _ in OVERPASS_CHAINS for wid in chain}
VD2_RAMP_ALL_WAYS: set[str] = {wid for _, chain, _ in VD2_RAMP_CHAINS for wid in chain}
TUNNEL_BOX_WAYS: set[str] = {wid for _, _, box, _ in TUNNEL_CHAINS for wid in box}
TUNNEL_RAMP_WAYS: set[str] = {
    wid for _, down, _, up in TUNNEL_CHAINS for wid in (down + up)
}
TUNNEL_ALL_WAYS: set[str] = TUNNEL_BOX_WAYS | TUNNEL_RAMP_WAYS

Z_TUNNEL = -6.0  # 4.70-4.75m clearance + ~1.25m roof slab under ground roads & railway
Z_GROUND = 0.0
Z_OVERPASS = 6.0  # 4.5m underpass clearance + ~1.5m deck structure
Z_VD2 = 14.0  # clears 6.0m overpass + 5.0m maxheight + ~3.0m box girder
OVERPASS_RAMP_LEN = 145.0

WIDTH_GROUND = 3.2
WIDTH_TUNNEL = 3.5  # Official spec: 3.5m/lane in Kim Đồng & ~3.5-4.0m/lane in Kim Liên (4 lanes)
WIDTH_OVERPASS = 3.5
WIDTH_VD2_MAIN = 3.75
WIDTH_VD2_RAMP = 4.20


def wgs84_to_utm48n(lon_deg: float, lat_deg: float) -> tuple[float, float]:
    """Convert WGS84 (lon, lat) in degrees to UTM Zone 48N (easting, northing) in meters."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996
    lon0 = math.radians(105.0)
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat, cos_lat, tan_lat = math.sin(lat), math.cos(lat), math.tan(lat)
    n_val = a / math.sqrt(1.0 - e2 * sin_lat * sin_lat)
    t_val = tan_lat * tan_lat
    c_val = ep2 * cos_lat * cos_lat
    a_val = cos_lat * (lon - lon0)
    e4, e6 = e2 * e2, e2 * e2 * e2
    m_val = a * (
        (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * lat
        - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * math.sin(2.0 * lat)
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * math.sin(4.0 * lat)
        - (35.0 * e6 / 3072.0) * math.sin(6.0 * lat)
    )
    easting = 500000.0 + k0 * n_val * (
        a_val
        + (1.0 - t_val + c_val) * (a_val**3) / 6.0
        + (5.0 - 18.0 * t_val + t_val * t_val + 72.0 * c_val - 58.0 * ep2) * (a_val**5) / 120.0
    )
    northing = k0 * (
        m_val
        + n_val
        * tan_lat
        * (
            (a_val**2) / 2.0
            + (5.0 - t_val + 9.0 * c_val + 4.0 * c_val * c_val) * (a_val**4) / 24.0
            + (61.0 - 58.0 * t_val + t_val * t_val + 600.0 * c_val - 330.0 * ep2) * (a_val**6) / 720.0
        )
    )
    return easting, northing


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
    """Ensure the expanded 5-intersection raw OSM extract is present on disk."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_OSM_PATH.exists() and not force_download:
        return RAW_OSM_PATH
    q = f"""[out:xml][timeout:60][bbox:{BBOX_SOUTH},{BBOX_WEST},{BBOX_NORTH},{BBOX_EAST}];
(
  way["highway"~"^(trunk|trunk_link|primary|primary_link|secondary|secondary_link|tertiary|tertiary_link)$"];
  way["railway"="rail"];
  way["building"];
  way["natural"~"^(water|wood)$"];
  way["waterway"~"^(river|riverbank|canal|stream)$"];
  way["leisure"~"^(park|garden)$"];
  relation["type"="restriction"];
  relation["building"];
);
(._;>;);
out body;
"""
    print("[1/6] Downloading expanded 5-intersection OSM XML via Overpass API ...")
    req = urllib.request.Request(
        "https://overpass-api.de/api/interpreter",
        data=("data=" + urllib.parse.quote(q)).encode("utf-8"),
        headers={"User-Agent": "AntigravitySUMOExtension/2.0"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        RAW_OSM_PATH.write_bytes(resp.read())
    return RAW_OSM_PATH


def sanitize_osm(raw_path: Path, clean_path: Path) -> None:
    """Filter OSM XML to arterial/collector roads + main North-South railway and fix tag issues."""
    print(f"[2/6] Sanitizing OSM XML -> {clean_path.name} ...")
    tree = ET.parse(raw_path)
    root = tree.getroot()

    kept_way_ids: set[str] = set()
    kept_node_ids: set[str] = set()
    ways_to_remove: list[ET.Element] = []

    # Kim Đồng surface lane standardization (uniform 3 lanes on Giải Phóng, 2 lanes on Kim Đồng/VĐ2.5, 1 lane slip)
    kimdong_gp_3lanes = {
        "926182259", "705794060", "1581836176", "1374079590", "705792271", "706502081", "705812474", "1298906827",
        "945322273", "1300236736", "705794061", "706502080", "706503526", "1377422706", "1581836175", "1374079589",
        "1258466935", "613324910",
    }
    kimdong_ew_2lanes = {
        "38136703", "38136704", "1460066607", "1460066608", "1576477440", "914593358",
    }
    kimdong_slip_1lane = {"1289419265", "1473626695"}
    # Remove noisy stubs:
    #  - Kim Đồng dead-end stubs (1473626698, 1473626694)
    #  - Kim Liên interior diagonal stub (1547484719)
    #  - Đại La WB duplicate parallel 2-lane stub (1119786563 + 1112836172) overlapping 4-lane 1077390705/1117717293,
    #    which caused an 84m internal junction bottleneck forcing queues into a single lane!
    remove_stub_ways = {"1473626698", "1473626694", "1547484719", "1119786563", "1112836172"}

    # Kim Liên surface standardization (clean 4-corner box above Hầm chui Kim Liên)
    kimlien_ns_3lanes = {"601455488", "601455489", "702919609", "962177672", "163843396", "163843397", "1576478274"}
    kimlien_ew_2lanes = {"136556857", "962177671", "947077276", "1333362368", "704626470", "813363002", "1333362367", "399835468"}
    kimlien_slip_1lane = {"136258914", "136258915", "136557767", "156006453"}

    # Phố Trần Đại Nghĩa (north of Đại La, right side when heading Đại La -> Trường Chinh):
    # Real-world wide 2 lanes/direction (fits 2 large cars side-by-side per direction)
    trandainghia_north_2lanes = {"50536193", "946030627", "953227384", "37731777", "1112836173", "1112836175", "946030628"}

    # Shift 2 Xã Đàn EB approach nodes slightly south (~7m) so Xã Đàn EB surface road cleanly flanks
    # the south side of Hầm chui Kim Liên instead of overlapping the tunnel edge.
    node_coord_tweaks = {
        "1495022756": ("21.0076000", "105.8407050"),
        "1497961283": ("21.0077550", "105.8402270"),
    }
    for n in root.findall("node"):
        nid = n.attrib["id"]
        if nid in node_coord_tweaks:
            n.attrib["lat"], n.attrib["lon"] = node_coord_tweaks[nid]

    for way in root.findall("way"):
        wid = way.attrib["id"]
        if wid in remove_stub_ways:
            ways_to_remove.append(way)
            continue
        tag_elems = {t.attrib["k"]: t for t in way.findall("tag")}
        hw = tag_elems["highway"].attrib["v"] if "highway" in tag_elems else ""
        rw = tag_elems["railway"].attrib["v"] if "railway" in tag_elems else ""
        rw_usage = tag_elems["usage"].attrib["v"] if "usage" in tag_elems else ""

        # Keep main roads + main North-South railway track only (exclude Giáp Bát freight yard sidings)
        keep_road = hw in KEEP_HIGHWAY_TYPES
        keep_rail = (rw == "rail") and (rw_usage == "main")
        if not (keep_road or keep_rail):
            ways_to_remove.append(way)
            continue

        # Fix documented OSM tag inconsistencies at Ngã tư Vọng
        if wid == "708920948" and "lanes" in tag_elems:
            tag_elems["lanes"].attrib["v"] = "2"
        elif wid == "711379740" and "lanes" in tag_elems:
            tag_elems["lanes"].attrib["v"] = "2"
        elif wid == "1552573213" and "lanes" in tag_elems:
            tag_elems["lanes"].attrib["v"] = "2"
        elif wid == "1077390705" and "turn:lanes" in tag_elems:
            tag_elems["turn:lanes"].attrib["v"] = "left|through|through|through"
        # Match inner under-viaduct lane counts beside the 4 NTV VĐ2 ramps to exact downstream merge widths
        # (outer 2L + ramp 1L + inner 2-3L == 5-6L) so ground lanes never widen into the ramp structure!
        elif wid in {"1112836174", "1077390706"}:
            if "lanes" in tag_elems:
                tag_elems["lanes"].attrib["v"] = "3"
            else:
                ET.SubElement(way, "tag", k="lanes", v="3")
        elif wid in {"764842481", "764842478"}:
            if "lanes" in tag_elems:
                tag_elems["lanes"].attrib["v"] = "2"
            else:
                ET.SubElement(way, "tag", k="lanes", v="2")

        # Standardize Kim Đồng, Kim Liên, and Phố Trần Đại Nghĩa (north) lane counts
        target_lanes: str | None = None
        if wid in kimdong_gp_3lanes or wid in kimlien_ns_3lanes:
            target_lanes = "3"
        elif wid in kimdong_ew_2lanes or wid in kimlien_ew_2lanes:
            target_lanes = "2"
        elif wid in kimdong_slip_1lane or wid in kimlien_slip_1lane:
            target_lanes = "1"
        elif wid in trandainghia_north_2lanes:
            # Bidirectional OSM ways (oneway != yes) require total lanes=4 (2 per direction); oneway ways get lanes=2
            is_oneway = tag_elems.get("oneway") is not None and tag_elems["oneway"].attrib["v"] == "yes"
            target_lanes = "2" if is_oneway else "4"

        if target_lanes is not None:
            if "lanes" in tag_elems:
                tag_elems["lanes"].attrib["v"] = target_lanes
            else:
                ET.SubElement(way, "tag", k="lanes", v=target_lanes)
            if "turn:lanes" in tag_elems:
                way.remove(tag_elems["turn:lanes"])

        # Connect Kim Đồng surface roads across North-South railway 391133907 via 2 level crossings
        if wid == "391133907":
            nds = list(way.findall("nd"))
            insert_idx = next((i for i, nd in enumerate(nds) if nd.attrib["ref"] == "5703694436"), None)
            if insert_idx is not None:
                nd_wb = ET.Element("nd", ref="99000000002")
                nd_eb = ET.Element("nd", ref="99000000001")
                way.insert(insert_idx, nd_eb)
                way.insert(insert_idx, nd_wb)

        # Detect all Vành đai 2 elevated main trunk ways dynamically
        if hw == "trunk" and tag_elems.get("bridge") is not None and tag_elems["bridge"].attrib["v"] == "yes":
            VD2_MAIN_WAYS.add(wid)

        # Keep ground-level stream bridges at layer=0 so they don't pop up in 3D,
        # while strictly preserving true multi-level structures (VĐ2, overpasses, tunnels).
        is_multilevel = (
            wid in VD2_MAIN_WAYS
            or wid in VD2_RAMP_ALL_WAYS
            or wid in OVERPASS_ALL_WAYS
            or wid in TUNNEL_ALL_WAYS
        )
        if not is_multilevel:
            if "layer" in tag_elems:
                way.remove(tag_elems["layer"])
            if "bridge" in tag_elems:
                way.remove(tag_elems["bridge"])

        # Ensure closed tunnel boxes explicitly keep layer=-1 and tunnel=yes
        if wid in TUNNEL_BOX_WAYS:
            if "layer" in tag_elems:
                tag_elems["layer"].attrib["v"] = "-1"
            else:
                ET.SubElement(way, "tag", k="layer", v="-1")
            if "tunnel" not in tag_elems:
                ET.SubElement(way, "tag", k="tunnel", v="yes")

        # Make the North-South single-track railway cleanly bidirectional in SUMO
        if keep_rail:
            if "oneway" in tag_elems:
                tag_elems["oneway"].attrib["v"] = "no"
            else:
                ET.SubElement(way, "tag", k="oneway", v="no")

        # Keep VĐ2 ramps and viaduct cleanly tagged for vehicle access (no motorcycles/bicycles/pedestrians)
        if wid in VD2_MAIN_WAYS or wid in VD2_RAMP_ALL_WAYS:
            for k, v in [("motorcycle", "no"), ("moped", "no"), ("bicycle", "no"), ("foot", "no")]:
                if k in tag_elems:
                    tag_elems[k].attrib["v"] = v
                else:
                    ET.SubElement(way, "tag", k=k, v=v)

        # Underpasses (Kim Liên & Kim Đồng): allow motorized traffic (car/moto/bus), prohibit bicycles & foot
        if wid in TUNNEL_ALL_WAYS:
            for k, v in [("bicycle", "no"), ("foot", "no")]:
                if k in tag_elems:
                    tag_elems[k].attrib["v"] = v
                else:
                    ET.SubElement(way, "tag", k=k, v=v)

        kept_way_ids.add(wid)
        for nd in way.findall("nd"):
            kept_node_ids.add(nd.attrib["ref"])

    for way in ways_to_remove:
        root.remove(way)

    # Inject the 2 synthetic Kim Đồng surface railway-crossing nodes (placed BEFORE <way> elements!)
    # and 2-lane E-W bridge ways connecting Định Công (VĐ2.5 surface) <-> Giải Phóng <-> Phố Kim Đồng.
    existing_node_ids = {n.attrib["id"] for n in root.findall("node")}
    req_nodes = {"13519594331", "13519594330", "5701252396", "5701252397", "436171607", "448845164"}
    if req_nodes.issubset(existing_node_ids):
        first_way_idx = next((i for i, ch in enumerate(list(root)) if ch.tag == "way"), len(root))
        for nid, lat, lon in [
            ("99000000001", "20.9835380", "105.8408140"),
            ("99000000002", "20.9838160", "105.8408180"),
        ]:
            rc_node = ET.Element("node", id=nid, lat=lat, lon=lon, version="1")
            ET.SubElement(rc_node, "tag", k="railway", v="level_crossing")
            root.insert(first_way_idx, rc_node)
            kept_node_ids.add(nid)

        first_rel_idx = next((i for i, ch in enumerate(list(root)) if ch.tag == "relation"), len(root))
        for wid, nd_refs in [
            ("99100000001", ["13519594331", "99000000001", "5701252396", "5701252397"]),  # EB: Định Công -> Kim Đồng
            ("99100000002", ["448845164", "436171607", "99000000002", "13519594330"]),    # WB: Kim Đồng -> Định Công
        ]:
            w_el = ET.Element("way", id=wid, version="1")
            for ref in nd_refs:
                ET.SubElement(w_el, "nd", ref=ref)
                kept_node_ids.add(ref)
            ET.SubElement(w_el, "tag", k="highway", v="primary")
            ET.SubElement(w_el, "tag", k="name", v="Đường Vành đai 2.5 (Mặt đất trên hầm Kim Đồng)")
            ET.SubElement(w_el, "tag", k="oneway", v="yes")
            ET.SubElement(w_el, "tag", k="lanes", v="2")
            root.insert(first_rel_idx, w_el)
            first_rel_idx += 1
            kept_way_ids.add(wid)
    else:
        print("      WARNING: Missing anchor nodes for Kim Đồng surface bridge:", req_nodes - existing_node_ids)

    # Filter relations: keep turn restrictions referencing kept ways only
    kept_rels = 0
    for rel in list(root.findall("relation")):
        rel_tags = {t.attrib["k"]: t.attrib["v"] for t in rel.findall("tag")}
        if rel_tags.get("type") != "restriction":
            root.remove(rel)
            continue
        valid = True
        for m in rel.findall("member"):
            if m.attrib["type"] == "way" and m.attrib["ref"] not in kept_way_ids:
                valid = False
                break
            if m.attrib["type"] == "node" and m.attrib["ref"] not in kept_node_ids:
                valid = False
                break
        if not valid:
            root.remove(rel)
        else:
            kept_rels += 1

    # Remove unreferenced nodes
    for node in list(root.findall("node")):
        if node.attrib["id"] not in kept_node_ids:
            root.remove(node)

    tree.write(clean_path, encoding="utf-8", xml_declaration=True)
    print(f"      Kept {len(kept_way_ids)} road/rail ways, {len(kept_node_ids)} nodes, {kept_rels} turn restrictions.")


def osm_way_id_from_edge_id(edge_id: str) -> str:
    """Extract the base OSM way ID from a SUMO edge ID (handles '-178102535#0' and '856460790-AddedOffRampEdge')."""
    base = edge_id.lstrip("-")
    base = base.split("#", 1)[0]
    return base.split("-", 1)[0]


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
    """Subdivide long straight segments so 3D vertical curves (bridges/ramps/tunnels) are smooth."""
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

    # Explicitly join multi-corner intersections into clean unified paved intersections:
    # 1. Đại La - Trần Đại Nghĩa (4 under-bridge nodes -> 1 junction, zero stopping under VĐ2)
    # 2. Nút giao trên Hầm Kim Liên (4 box corners -> 1 unified asphalt junction, smooth curved/diagonal turns)
    # 3. Nút giao trên Hầm Kim Đồng (4 surface corners + 2 rail crossings -> 1 unified asphalt junction)
    join_xml_path = PLAIN_DIR / "custom_joins.nod.xml"
    join_xml_path.write_text(
        '<nodes>\n'
        '    <join nodes="5662889815 9878572066 9878572075 642960782"/>\n'
        '    <join nodes="1755146806 1755146784 1755146759 1755146742"/>\n'
        '    <join nodes="436171607 448845164 5701252396 5701252397 99000000001 99000000002"/>\n'
        '</nodes>\n',
        encoding="utf-8",
    )

    cmd = [
        netconvert,
        "--osm-files", str(clean_osm),
        "--node-files", str(join_xml_path),
        "--type-files", str(typemap),
        "--plain-output-prefix", str(prefix),
        "--output-file", str(PLAIN_DIR / "stage1_raw.net.xml"),
        "--geometry.remove",
        "--junctions.join",
        "--junctions.join-dist", "12",
        "--junctions.join-exclude", "98024389,443766296",
        "--tls.guess-signals",
        "--tls.discard-simple",
        "--tls.join",
        "--tls.join-dist", "25",
        "--tls.default-type", "static",
        "--osm.turn-lanes",
        "--output.street-names",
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
    """Inject exact 4-level z elevations (-6m, 0m, +6m, +14m), lane widths, and access rules."""
    print("[4/6] Applying exact 4-level 3D elevation profiles, lane widths, and access rules ...")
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
        chain_edges: list[ET.Element] = []
        for wid in way_ids:
            sub = [e for e in edges_by_way.get(wid, []) if not e.attrib["id"].startswith("-")]
            if not sub:
                sub = edges_by_way.get(wid, [])

            def seg_key(el: ET.Element) -> int:
                eid = el.attrib["id"]
                return int(eid.split("#")[1]) if "#" in eid else 0

            chain_edges.extend(sorted(sub, key=seg_key))
        return chain_edges

    def apply_ramp_z(
        chain: list[ET.Element],
        z_start: float,
        z_end: float,
        flat_start: float = 0.0,
        flat_end: float = 0.0,
    ) -> float:
        edge_pts_list = [densify_polyline(get_edge_pts(e), max_step=12.0) for e in chain]
        edge_lens = [polyline_cum_lengths(pts)[-1] for pts in edge_pts_list]
        total_len = sum(edge_lens)
        if total_len <= 0:
            return 0.0
        slope_start = min(flat_start, total_len * 0.25)
        slope_end = max(slope_start + 1.0, total_len - min(flat_end, total_len * 0.25))
        slope_len = slope_end - slope_start
        offset = 0.0
        for e, pts2d, elen in zip(chain, edge_pts_list, edge_lens):
            cums = polyline_cum_lengths(pts2d)
            pts3d: list[tuple[float, float, float]] = []
            for (x, y), s in zip(pts2d, cums):
                d = offset + s
                if d <= slope_start:
                    frac = 0.0
                elif d >= slope_end:
                    frac = 1.0
                else:
                    frac = (d - slope_start) / slope_len
                smooth = 3 * frac * frac - 2 * frac * frac * frac
                z = z_start + (z_end - z_start) * smooth
                pts3d.append((x, y, z))
            e.attrib["shape"] = format_shape_3d(pts3d)
            if e.attrib["from"] in node_elems:
                node_elems[e.attrib["from"]].attrib["z"] = f"{pts3d[0][2]:.2f}"
            if e.attrib["to"] in node_elems:
                node_elems[e.attrib["to"]].attrib["z"] = f"{pts3d[-1][2]:.2f}"
            offset += elen
        return total_len

    # 1. Level 3: Vành đai 2 main viaduct -> flat Z_VD2 (+14.0 m)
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

    # 2. Level 3 Ramps: smooth S-curve z from 0.0 m <-> +14.0 m with 35m flat touchdown zone at z=0m
    #    so the ramp meets ground level BEFORE merging with adjacent surface carriageways.
    ramp_polylines_3d: dict[str, list[tuple[float, float, float]]] = {}
    for ramp_name, way_ids, goes_up in VD2_RAMP_CHAINS:
        chain = order_chain_edges(way_ids)
        if not chain:
            print(f"      WARNING: empty ramp chain for {ramp_name}")
            continue
        z0, z1 = (Z_GROUND, Z_VD2) if goes_up else (Z_VD2, Z_GROUND)
        is_ntv = ramp_name.startswith("ntv_")
        tlen = apply_ramp_z(
            chain,
            z0,
            z1,
            flat_start=35.0 if (is_ntv and goes_up) else 0.0,
            flat_end=35.0 if (is_ntv and not goes_up) else 0.0,
        )
        # Collect dense 3D polyline for clearance checks against flanking ground roads
        rpts: list[tuple[float, float, float]] = []
        for ce in chain:
            for tok in ce.attrib.get("shape", "").split():
                ps = [float(v) for v in tok.split(",")]
                rpts.append((ps[0], ps[1], ps[2] if len(ps) > 2 else 0.0))
        ramp_polylines_3d[ramp_name] = rpts
        print(f"      Ramp {ramp_name}: {len(chain)} edges, len={tlen:.1f}m, z={z0}->{z1}m")

    # 3. Level 2: Overpasses -> smooth rise 0 -> peak_z -> 0
    for op_name, way_ids, peak_z in OVERPASS_CHAINS:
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
                    z = peak_z * (3 * f * f - 2 * f * f * f)
                elif d > total_len - ramp_len:
                    f = (total_len - d) / ramp_len
                    z = peak_z * (3 * f * f - 2 * f * f * f)
                else:
                    z = peak_z
                pts3d.append((x, y, z))
            e.attrib["shape"] = format_shape_3d(pts3d)
            if e.attrib["from"] in node_elems:
                node_elems[e.attrib["from"]].attrib["z"] = f"{pts3d[0][2]:.2f}"
            if e.attrib["to"] in node_elems:
                node_elems[e.attrib["to"]].attrib["z"] = f"{pts3d[-1][2]:.2f}"
            offset += elen
        print(f"      Overpass {op_name}: {len(chain)} edges, len={total_len:.1f}m, peak z=+{peak_z}m")

    # 4. Level 0: Underground Tunnels (Kim Liên & Kim Đồng) -> smooth 0.0m -> -6.0m -> 0.0m
    # Note: netconvert --geometry.remove merges ramp_down + closed_box + ramp_up into one continuous edge
    # (~628-783m). Applying a symmetric U-curve along the combined chain ensures both portals meet ground
    # level cleanly at z=0.0m while the middle ~140-260m box stays flat at z=-6.0m under Giải Phóng & rail.
    for tun_name, down_ways, box_ways, up_ways in TUNNEL_CHAINS:
        chain = order_chain_edges(down_ways + box_ways + up_ways)
        if not chain:
            print(f"      WARNING: empty tunnel chain for {tun_name}")
            continue
        edge_pts_list = [densify_polyline(get_edge_pts(e), max_step=15.0) for e in chain]
        edge_lens = [polyline_cum_lengths(pts)[-1] for pts in edge_pts_list]
        total_len = sum(edge_lens)
        ramp_len = min(220.0, total_len * 0.36)

        offset = 0.0
        for e, pts2d, elen in zip(chain, edge_pts_list, edge_lens):
            cums = polyline_cum_lengths(pts2d)
            pts3d = []
            for (x, y), s in zip(pts2d, cums):
                d = offset + s
                if d < ramp_len:
                    f = d / ramp_len
                    z = Z_TUNNEL * (3 * f * f - 2 * f * f * f)
                elif d > total_len - ramp_len:
                    f = (total_len - d) / ramp_len
                    z = Z_TUNNEL * (3 * f * f - 2 * f * f * f)
                else:
                    z = Z_TUNNEL
                pts3d.append((x, y, z))
            e.attrib["shape"] = format_shape_3d(pts3d)
            if e.attrib["from"] in node_elems:
                node_elems[e.attrib["from"]].attrib["z"] = f"{pts3d[0][2]:.2f}"
            if e.attrib["to"] in node_elems:
                node_elems[e.attrib["to"]].attrib["z"] = f"{pts3d[-1][2]:.2f}"
            offset += elen
        print(
            f"      Tunnel {tun_name}: {len(chain)} edges, total len={total_len:.1f}m, "
            f"ramps={ramp_len:.0f}m, box={max(0.0, total_len - 2*ramp_len):.0f}m (z={Z_TUNNEL}m)"
        )

    # 5. Apply lane widths, speeds, and vehicle class permissions across all edges
    counts = {"vd2_main": 0, "vd2_ramp": 0, "overpass": 0, "tunnel": 0, "rail": 0, "ground": 0}
    for e in edg_root.findall("edge"):
        wid = osm_way_id_from_edge_id(e.attrib["id"])
        etype = e.attrib.get("type", "")
        is_rail = "rail" in etype or e.attrib.get("allow") == "rail"

        if is_rail:
            e.attrib["width"] = "3.0"
            e.attrib["speed"] = "16.67"  # 60 km/h urban railway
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
        elif wid in TUNNEL_ALL_WAYS:
            e.attrib["width"] = f"{WIDTH_TUNNEL:.2f}"
            e.attrib["speed"] = "13.89"  # 50 km/h inside urban underpass
            e.attrib["allow"] = "passenger motorcycle bus"
            e.attrib.pop("disallow", None)
            counts["tunnel"] += 1
        else:
            # Phố Trần Đại Nghĩa (north of Đại La): wider 3.50m/lane x 2 lanes = 7.0m per direction
            # so 2 large cars/buses comfortably drive side-by-side per direction.
            if wid in {"50536193", "946030627", "953227384", "37731777"}:
                e.attrib["width"] = "3.50"
            else:
                e.attrib["width"] = f"{WIDTH_GROUND:.2f}"
            e.attrib["allow"] = "passenger motorcycle bus"
            e.attrib.pop("disallow", None)
            pts2d = get_edge_pts(e)
            e.attrib["shape"] = format_shape_3d([(x, y, Z_GROUND) for x, y in pts2d])
            counts["ground"] += 1

        for lane in e.findall("lane"):
            lane.attrib["width"] = e.attrib["width"]
            lane.attrib["allow"] = e.attrib["allow"]
            lane.attrib.pop("disallow", None)

    # 5b. Enforce strict horizontal clearance around all 4 NTV VĐ2 ramp feet so NO ground carriageway
    #     ever overlaps or cuts through the solid low-elevation ramp abutment (z > 0.1m).
    #     Each entry: (edge_id, ramp_name, y_sign (+1=push North, -1=push South), min_center_dist_m)
    edges_by_id = {e.attrib["id"]: e for e in edg_root.findall("edge")}
    ramp_clearance_specs = [
        # Đại La WB (ntv_east_down): inner 3L pushed South under VĐ2, outer 2L pushed North
        ("1112836174#3", "ntv_east_down", -1.0, 9.2),
        ("946030629#2",  "ntv_east_down", +1.0, 7.6),
        # Đại La EB (ntv_east_up): inner 3L pushed North under VĐ2, outer 2L pushed South
        ("1077390706#0", "ntv_east_up",   +1.0, 9.2),
        ("708607650#0",  "ntv_east_up",   -1.0, 7.6),
        # Trường Chinh EB (ntv_west_down): inner 2L pushed North under VĐ2, outer 2L pushed South
        ("764842481#1",  "ntv_west_down", +1.0, 7.8),
        ("848915397",    "ntv_west_down", -1.0, 7.6),
        # Trường Chinh WB (ntv_west_up): inner 2L pushed South under VĐ2, outer 2L pushed North
        ("764842478#0",  "ntv_west_up",   -1.0, 7.8),
        ("704641291#0",  "ntv_west_up",   +1.0, 7.6),
    ]
    adjusted_gnd = 0
    for geid, rname, y_sign, min_dist in ramp_clearance_specs:
        ge = edges_by_id.get(geid)
        rpts = ramp_polylines_3d.get(rname)
        if ge is None or not rpts:
            continue
        pts2d = densify_polyline(get_edge_pts(ge), max_step=12.0)
        if len(pts2d) < 3:
            continue
        cums = polyline_cum_lengths(pts2d)
        total_l = cums[-1]
        # Determine which end of the ground edge touches the ramp touchdown node (z ~ 0)
        touch_pt = rpts[0] if rpts[0][2] < rpts[-1][2] else rpts[-1]
        d_start_touch = math.hypot(pts2d[0][0] - touch_pt[0], pts2d[0][1] - touch_pt[1])
        d_end_touch = math.hypot(pts2d[-1][0] - touch_pt[0], pts2d[-1][1] - touch_pt[1])
        touch_at_start = d_start_touch < d_end_touch

        new_pts: list[tuple[float, float, float]] = [(pts2d[0][0], pts2d[0][1], Z_GROUND)]
        for i in range(1, len(pts2d) - 1):
            px, py = pts2d[i]
            # Find nearest ramp point in 2D
            best_i = min(range(len(rpts)), key=lambda k: (rpts[k][0] - px) ** 2 + (rpts[k][1] - py) ** 2)
            rx, ry, rz = rpts[best_i]
            # Ramp unit tangent -> perpendicular pointing in y_sign (North if +1, South if -1)
            j0 = max(0, best_i - 1)
            j1 = min(len(rpts) - 1, best_i + 1)
            tx, ty = rpts[j1][0] - rpts[j0][0], rpts[j1][1] - rpts[j0][1]
            tlen = math.hypot(tx, ty) or 1.0
            nx, ny = -ty / tlen, tx / tlen
            if ny * y_sign < 0:
                nx, ny = -nx, -ny
            # Signed lateral distance along (nx, ny) from ramp centerline
            signed_d = (px - rx) * nx + (py - ry) * ny
            # Smooth taper to 0 over the 35m flat ground merge zone so endpoints connect cleanly
            dist_from_touch = cums[i] if touch_at_start else (total_l - cums[i])
            dist_from_other = (total_l - cums[i]) if touch_at_start else cums[i]
            if rz > 0.08 and rz < 12.0:
                w_t = min(1.0, max(0.0, (dist_from_touch - 8.0) / 26.0))
                w_o = min(1.0, max(0.0, dist_from_other / 25.0))
                w_smooth = (3 * w_t * w_t - 2 * w_t * w_t * w_t) * (3 * w_o * w_o - 2 * w_o * w_o * w_o)
                need = max(0.0, min_dist - signed_d) * w_smooth
                px += nx * need
                py += ny * need
            new_pts.append((px, py, Z_GROUND))
        new_pts.append((pts2d[-1][0], pts2d[-1][1], Z_GROUND))
        ge.attrib["shape"] = format_shape_3d(new_pts)
        adjusted_gnd += 1
    print(f"      Enforced VĐ2 ramp-foot lateral clearance on {adjusted_gnd} flanking ground roads.")

    # Ensure ground-level railway crossings stay at z=0.0, and promote coordinated TLS at all 5 major intersections:
    # - TLS_NGATUVONG (Ngã tư Vọng)
    # - TLS_KIMDONG (Kim Đồng surface 4-way)
    # - TLS_KIMLIEN (4-corner surface square on top of Hầm chui Kim Liên)
    # - TLS_TC_LTT (Trường Chinh - Lê Trọng Tấn - Tôn Thất Tùng — stop-bars OUTSIDE VĐ2 bridge!)
    # - TLS_DAILA_TDN (Đại La - Trần Đại Nghĩa joined single junction — ZERO stopping under VĐ2!)
    tls_groups: dict[str, list[str]] = {
        "TLS_NGATUVONG": [],
        "TLS_KIMDONG": [],
        "TLS_KIMLIEN": [],
        "TLS_TC_LTT": [],
        "TLS_DAILA_TDN": [],
    }
    renamed_old_tls: set[str] = set()
    for n in nod_root.findall("node"):
        if n.attrib.get("type") == "rail_crossing":
            n.attrib["z"] = f"{Z_GROUND:.2f}"
        nid = n.attrib["id"]
        if any(tok in nid for tok in ("5689263056", "5689263057", "5689263058", "8432307741")):
            tl_id = "TLS_NGATUVONG"
        elif any(tok in nid for tok in ("436171607", "448845164", "5701252396", "5701252397")):
            tl_id = "TLS_KIMDONG"
        elif any(tok in nid for tok in ("1755146806", "1755146784", "1755146759", "1755146742")):
            tl_id = "TLS_KIMLIEN"
        elif any(tok in nid for tok in ("4599745018", "7985603136", "7985603138", "98027697")):
            tl_id = "TLS_TC_LTT"
        elif any(tok in nid for tok in ("5662889815", "9878572066", "9878572075", "642960782")):
            tl_id = "TLS_DAILA_TDN"
        elif nid == "443770462":
            # Slip-lane merge 14m east of Kim Liên: must be uncontrolled priority merge so
            # eastbound vehicles exiting Kim Liên never stop and spill back into the intersection.
            old_tl = n.attrib.get("tl")
            if old_tl:
                renamed_old_tls.add(old_tl)
            n.attrib["type"] = "priority"
            n.attrib.pop("tl", None)
            n.attrib.pop("tlType", None)
            continue
        else:
            continue
        old_tl = n.attrib.get("tl")
        if old_tl and old_tl != tl_id:
            renamed_old_tls.add(old_tl)
        n.attrib["type"] = "traffic_light"
        n.attrib["tl"] = tl_id
        n.attrib["tlType"] = "static"
        n.attrib["keepClear"] = "true"
        tls_groups[tl_id].append(nid)
    for tl_id, nlist in tls_groups.items():
        print(f"      Assigned coordinated {tl_id} (keepClear=true) to: {nlist}")

    # Remove stale Stage-1 tlLogic/connection entries for renamed TLS IDs so Stage 2 generates clean programs
    tll_path = Path(f"{prefix}.tll.xml")
    if renamed_old_tls and tll_path.exists():
        tll_tree = ET.parse(tll_path)
        tll_root = tll_tree.getroot()
        for el in list(tll_root):
            if el.attrib.get("id") in renamed_old_tls or el.attrib.get("tl") in renamed_old_tls:
                tll_root.remove(el)
        tll_tree.write(tll_path, encoding="utf-8", xml_declaration=True)

    # Patch plain .con.xml to fix multi-lane straight connectivity at Đại La - Trần Đại Nghĩa:
    # 1. Đại La WB (1077390705#0, 4 lanes -> 1112836174#0, 3 lanes): connect ALL 4 lanes L0..L3 cleanly
    #    straight to main WB Đại La (L0->L0, L1->L1, L2->L1, L3->L2) so queued vehicles spread across all 4 lanes.
    # 2. Đại La EB (1077390706#1 -> 1185723931#0 -> 1112836176#0 & 708607650#1 -> 1119786564#0): connect all
    #    straight lanes so EB queues also spread evenly across lanes.
    con_path = Path(f"{prefix}.con.xml")
    if con_path.exists():
        con_tree = ET.parse(con_path)
        con_root = con_tree.getroot()
        existing_conns: set[tuple[str, str, str, str]] = set()
        # 1. Prune redundant fan-out crossing connections on Đại La WB L2 so L0->L0, L1->L1, L2->L1, L3->L2
        #    all receive clean priority green ('G') without internal merge conflicts.
        # 2. Give both VĐ2 down-ramps (1374459657 West & 1374459654 East) their OWN exclusive target lane L2
        #    (outer 2L -> L0,L1 | ramp 1L -> L2 | inner 2-3L -> L3..L4/L5) so ramp vehicles NEVER stop/yield
        #    at the foot of the ramp (state='M' free-flow merge!).
        remove_conns: set[tuple[str, str, str, str]] = {
            ("1117717293#1", "2", "1112836174#0", "0"),
            ("1117717293#1", "2", "1112836174#0", "2"),
            ("848915397", "1", "944894013", "2"),
            ("946030629#2", "1", "1119786561", "2"),
            ("1374459654", "0", "1119786561", "3"),
        }
        for c in list(con_root.findall("connection")):
            key = (
                c.attrib.get("from", ""),
                c.attrib.get("fromLane", ""),
                c.attrib.get("to", ""),
                c.attrib.get("toLane", ""),
            )
            if key in remove_conns:
                con_root.remove(c)
                continue
            existing_conns.add(key)

        add_conns = [
            # Đại La WB: all 4 lanes L0..L3 of 1117717293#1 connect straight to 3-lane main WB Đại La (1112836174#0)
            ("1117717293#1", "0", "1112836174#0", "0"),
            ("1117717293#1", "1", "1112836174#0", "1"),
            ("1117717293#1", "2", "1112836174#0", "1"),
            ("1117717293#1", "3", "1112836174#0", "2"),
            # Đại La EB: spread all lanes cleanly across 1077390706#1 & 708607650#1
            ("1077390706#1", "2", "1112836176#0", "1"),
            ("708607650#1", "1", "1119786564#0", "1"),
            # Trường Chinh EB: eliminate dead-end L3 at 6415691012 & allow L0 straight at 1884805093 (zero weaving jam!)
            ("704641292", "3", "764842481#0", "0"),
            ("944894013", "0", "952211060#0", "0"),
        ]
        added_cnt = 0
        for fe, fl, te, tl_l in add_conns:
            if (fe, fl, te, tl_l) not in existing_conns:
                ET.SubElement(
                    con_root,
                    "connection",
                    {"from": fe, "to": te, "fromLane": fl, "toLane": tl_l},
                )
                existing_conns.add((fe, fl, te, tl_l))
                added_cnt += 1
        con_tree.write(con_path, encoding="utf-8", xml_declaration=True)
        print(f"      Patched lane connectivity in {con_path.name} (+{added_cnt} multi-lane connections)")

    nod_tree.write(nod_path, encoding="utf-8", xml_declaration=True)
    edg_tree.write(edg_path, encoding="utf-8", xml_declaration=True)
    print(f"      Classified edges: {counts}")


def _apply_split_phase_tunnel_surface_tls(net_path: Path) -> None:
    """Configure 4-phase per-approach split phasing at Kim Liên & Kim Đồng surface intersections.

    Real-world behavior above both underpasses:
      - Vehicles stop ONLY BEFORE entering the intersection (at the 4 outer approach stop-bars).
      - When an approach gets green, vehicles proceed freely in ALL directions (straight / left / right).
      - All internal box connectors (inside the intersection) remain permanently GREEN ('G') across every
        phase (including yellow & all-red clearance) so ZERO vehicles ever stop inside the intersection.
    """
    tree = ET.parse(net_path)
    root = tree.getroot()
    tls_by_id = {tl.attrib["id"]: tl for tl in root.findall("tlLogic")}

    def build_split_program(
        tl_id: str,
        approaches: list[tuple[set[str], set[str], int]],
        internal_edges: set[str],
        rail_outer_edges: set[str] | None = None,
        rail_yield_pairs: set[tuple[str, str]] | None = None,
        yellow_s: int = 3,
        all_red_s: int = 3,
    ) -> None:
        tl = tls_by_id.get(tl_id)
        if tl is None:
            return
        conns = [c for c in root.findall("connection") if c.attrib.get("tl") == tl_id]
        if not conns:
            return
        max_idx = max(int(c.attrib["linkIndex"]) for c in conns)
        n_links = max_idx + 1
        link_meta: dict[int, tuple[str, str, str]] = {}
        for c in conns:
            idx = int(c.attrib["linkIndex"])
            link_meta[idx] = (c.attrib["from"], c.attrib["to"], c.attrib.get("dir", "s"))

        rail_outer = rail_outer_edges or set()
        rail_yield = rail_yield_pairs or set()

        def make_state(active_edges: set[str], active_internals: set[str], phase_kind: str, rail_green: bool) -> str:
            chars: list[str] = []
            for idx in range(n_links):
                fe, te, cdir = link_meta.get(idx, ("", "", "s"))
                if fe in internal_edges:
                    # Active-direction internal connectors get 'G'; inactive internal connectors & U-turns
                    # get 'g' so any straggler clears immediately while eliminating SUMO 'unsafe G' warnings.
                    if cdir == "t":
                        chars.append("g")
                    elif phase_kind == "all_red" or fe in active_internals:
                        chars.append("G")
                    else:
                        chars.append("g")
                elif fe in rail_outer:
                    if rail_green:
                        chars.append("G" if phase_kind == "green" else ("y" if phase_kind == "yellow" else "r"))
                    else:
                        chars.append("r")
                elif fe in active_edges:
                    if phase_kind == "green":
                        # Yield at outer stop-bar ONLY if a train is simultaneously green on a crossing track
                        chars.append("g" if (rail_green and (fe, te) in rail_yield) else "G")
                    elif phase_kind == "yellow":
                        chars.append("y")
                    else:
                        chars.append("r")
                else:
                    chars.append("r")
            return "".join(chars)

        for ph in list(tl.findall("phase")):
            tl.remove(ph)

        for step_i, (app_edges, app_internals, green_s) in enumerate(approaches):
            rail_on = bool(rail_outer) and (step_i == 0)
            ET.SubElement(
                tl, "phase", {"duration": str(green_s), "state": make_state(app_edges, app_internals, "green", rail_on)}
            )
            ET.SubElement(
                tl, "phase", {"duration": str(yellow_s), "state": make_state(app_edges, app_internals, "yellow", rail_on)}
            )
            ET.SubElement(
                tl, "phase", {"duration": str(all_red_s), "state": make_state(set(), internal_edges, "all_red", False)}
            )

        total_cycle = sum(g + yellow_s + all_red_s for _, _, g in approaches)
        print(f"      Configured 4-phase split TLS {tl_id}: {n_links} links, cycle={total_cycle}s (zero interior stops)")

    # 1. Nút giao trên Hầm Kim Liên (unified single paved junction: Lê Duẩn SB, Giải Phóng NB, Đại Cồ Việt WB, Xã Đàn EB)
    build_split_program(
        tl_id="TLS_KIMLIEN",
        approaches=[
            ({"163843396#1"}, set(), 22),  # North: Đường Lê Duẩn (SB) -> straight / diagonal-arc left / right
            ({"702919609#0"}, set(), 22),  # South: Đường Giải Phóng (NB) -> straight / diagonal-arc left / right
            ({"813363002#1"}, set(), 18),  # East:  Đường Đại Cồ Việt (WB) -> straight / diagonal-arc left / right
            ({"947077276#2"}, set(), 18),  # West:  Phố Xã Đàn (EB) -> straight / diagonal-arc left / right
        ],
        internal_edges=set(),
    )

    # 2. Nút giao trên Hầm Kim Đồng (unified single paved junction: Giải Phóng SB/NB, Kim Đồng WB, Định Công EB + Rail)
    build_split_program(
        tl_id="TLS_KIMDONG",
        approaches=[
            ({"705792271#0"}, set(), 22),    # North: Giải Phóng SB + rail pass-through
            ({"706502080#0"}, set(), 22),    # South: Giải Phóng NB -> straight / diagonal-arc left / right
            ({"1460066608#0"}, set(), 18),   # East:  Phố Kim Đồng WB -> straight / diagonal-arc left / right
            ({"99100000001#0"}, set(), 18),  # West:  Định Công / VĐ2.5 EB -> straight / diagonal-arc left / right
        ],
        internal_edges=set(),
        rail_outer_edges={"391133907#1", "-391133907#3"},
        rail_yield_pairs={("705792271#0", "99100000002#2")},
    )

    tree.write(net_path, encoding="utf-8", xml_declaration=True)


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
        "--output.street-names",
        "--tls.default-type", "static",
        "--no-warnings",
    ]
    print(f"[5/6] Compiling final 4-level 3D network -> {FINAL_NET_PATH.name} ...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr)
        raise RuntimeError(f"netconvert Stage 2 failed with code {res.returncode}")

    _apply_split_phase_tunnel_surface_tls(FINAL_NET_PATH)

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
    bucket = sum(ord(ch) for ch in pid) % 5
    return 9.5 + bucket * 1.5


def _generate_bridge_piers(final_net: Path) -> list[ET.Element]:
    """Generate 3D concrete piers along the full Vành đai 2 viaduct & Cầu vượt Ngã tư Vọng."""
    net_root = ET.parse(final_net).getroot()
    loc = net_root.find("location")
    off_x, off_y = (float(v) for v in loc.attrib["netOffset"].split(",")) if loc is not None else (0.0, 0.0)

    def to_xy(lon: float, lat: float) -> tuple[float, float]:
        e, n = wgs84_to_utm48n(lon, lat)
        return e + off_x, n + off_y

    # Clear spans over major ground intersections so piers never block cross-traffic
    clear_boxes = [
        (*to_xy(*INTERSECTION_COORDS_WGS84["ngatuvong"]), 50.0),
        (*to_xy(*INTERSECTION_COORDS_WGS84["truongchinh_ltt_ttt"]), 42.0),
        (*to_xy(*INTERSECTION_COORDS_WGS84["daila_trandainghia"]), 36.0),
    ]
    ntv_cx, ntv_cy = to_xy(*INTERSECTION_COORDS_WGS84["ngatuvong"])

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

    # Vành đai 2 trên cao piers along all Eastbound main deck segments (offset +4.6m into median)
    vd2_eb_wids = {"856460790", "1374459653", "856460792", "1576478102"}
    pier_idx = 0
    for eid, edge in edges.items():
        if osm_way_id_from_edge_id(eid) not in vd2_eb_wids:
            continue
        lane = edge.find("lane")
        if lane is None or "shape" not in lane.attrib:
            continue
        pts = parse_shape_2d(lane.attrib["shape"])
        cums = polyline_cum_lengths(pts)
        total = cums[-1]
        s = 25.0
        while s < total - 25.0:
            for i in range(len(pts) - 1):
                if cums[i] <= s <= cums[i + 1] and cums[i + 1] > cums[i]:
                    f = (s - cums[i]) / (cums[i + 1] - cums[i])
                    x = pts[i][0] + f * (pts[i + 1][0] - pts[i][0])
                    y = pts[i][1] + f * (pts[i + 1][1] - pts[i][1])
                    ang = math.atan2(pts[i + 1][1] - pts[i][1], pts[i + 1][0] - pts[i][0])
                    mx = x - 4.6 * math.sin(ang)
                    my = y + 4.6 * math.cos(ang)
                    if all(math.hypot(mx - bx, my - by) > rad for bx, by, rad in clear_boxes):
                        add_pier_poly(f"pier_vd2_{pier_idx:03d}", mx, my, half_w=1.2, half_l=2.0, angle_rad=ang, height=13.4)
                        pier_idx += 1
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
                        if math.hypot(mx - ntv_cx, my - ntv_cy) > 32.0:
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
    parser = argparse.ArgumentParser(description="Build 4-level 3D 5-intersection SUMO network around Ngã tư Vọng.")
    parser.add_argument("--redownload", action="store_true", help="Re-download raw OSM extract via Overpass.")
    args = parser.parse_args()

    raw_osm = ensure_raw_osm(force_download=args.redownload)
    sanitize_osm(raw_osm, CLEAN_OSM_PATH)
    prefix = extract_plain_xml(CLEAN_OSM_PATH)
    apply_3d_elevation_and_specs(prefix)
    compile_final_net(prefix)
    build_landscape_polygons(raw_osm, FINAL_NET_PATH)
    print("\nDONE! Built 4-level 3D 5-intersection Ngã tư Vọng SUMO network successfully.")


if __name__ == "__main__":
    main()
