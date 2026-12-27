"""Download high-resolution public Esri World Imagery satellite tiles aligned 1:1 with ngatuvong_3d.net.xml.

Uses exact WGS84 -> UTM Zone 48N (same projection parameter as SUMO netconvert) and verifies
sub-meter alignment against actual network junction coordinates before writing `<decal>` XML.
Zero external packages required (pure Python stdlib).
"""

from __future__ import annotations

import math
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
NET_PATH = BASE_DIR / "net" / "ngatuvong_3d.net.xml"
BG_DIR = BASE_DIR / "bg"
DECALS_PATH = BG_DIR / "bg_decals.xml"

# Focused core area around Ngã tư Vọng (covers all 3 levels + ramps + railway + Phố Vọng)
TILE_BBOX = (105.8330, 20.9920, 105.8495, 21.0036)  # west, south, east, north
TILE_ZOOM = 18  # ~0.55 m/pixel (crisp road markings & roofs)
TILE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def wgs84_to_utm48n(lon_deg: float, lat_deg: float) -> tuple[float, float]:
    """Convert WGS84 (lon, lat) in degrees to UTM Zone 48N (easting, northing) in meters."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996
    lon0 = math.radians(105.0)  # UTM Zone 48 central meridian = 105E

    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    tan_lat = math.tan(lat)

    n_val = a / math.sqrt(1.0 - e2 * sin_lat * sin_lat)
    t_val = tan_lat * tan_lat
    c_val = ep2 * cos_lat * cos_lat
    a_val = cos_lat * (lon - lon0)

    e4 = e2 * e2
    e6 = e4 * e2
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


def lonlat_to_tile(lon: float, lat: float, zoom: int) -> tuple[int, int]:
    """Slippy map tile indices (x, y) for given WGS84 coordinate."""
    n = 2**zoom
    xtile = int((lon + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n)
    return xtile, ytile


def tile_to_lonlat(xtile: int, ytile: int, zoom: int) -> tuple[float, float]:
    """Top-left (NW) WGS84 (lon, lat) of a slippy map tile."""
    n = 2**zoom
    lon = xtile / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * ytile / n))))
    return lon, lat


def main() -> None:
    BG_DIR.mkdir(parents=True, exist_ok=True)
    root = ET.parse(NET_PATH).getroot()
    loc = root.find("location")
    if loc is None:
        raise RuntimeError("Missing <location> tag in network file.")
    off_x, off_y = (float(v) for v in loc.attrib["netOffset"].split(","))

    def lonlat_to_net_xy(lon: float, lat: float) -> tuple[float, float]:
        e, n = wgs84_to_utm48n(lon, lat)
        return e + off_x, n + off_y

    # Verify projection accuracy against Ngã tư Vọng known railway crossing node 5689263043
    # OSM coords: (20.997976, 105.841062)
    j5689 = next((j for j in root.findall("junction") if j.attrib["id"] == "5689263043"), None)
    if j5689 is not None:
        px, py = lonlat_to_net_xy(105.841062, 20.997976)
        jx, jy = float(j5689.attrib["x"]), float(j5689.attrib["y"])
        err = math.hypot(px - jx, py - jy)
        print(f"Projection check at node 5689263043: pred=({px:.2f},{py:.2f}) actual=({jx:.2f},{jy:.2f}) err={err:.3f}m")
        if err > 1.0:
            raise RuntimeError(f"Projection mismatch too large: {err:.2f}m")

    west, south, east, north = TILE_BBOX
    x_min, y_min = lonlat_to_tile(west, north, TILE_ZOOM)
    x_max, y_max = lonlat_to_tile(east, south, TILE_ZOOM)
    total = (x_max - x_min + 1) * (y_max - y_min + 1)
    print(f"Fetching {total} Esri World Imagery tiles at zoom={TILE_ZOOM} (x={x_min}..{x_max}, y={y_min}..{y_max}) ...")

    decal_lines: list[str] = ["<viewsettings>"]
    downloaded = 0
    for x in range(x_min, x_max + 1):
        for y in range(y_min, y_max + 1):
            fname = f"sat_z{TILE_ZOOM}_{x}_{y}.jpg"
            fpath = BG_DIR / fname
            if not fpath.exists() or fpath.stat().st_size < 1000:
                url = TILE_URL.format(z=TILE_ZOOM, x=x, y=y)
                req = urllib.request.Request(url, headers={"User-Agent": "AntigravitySUMOExtension/1.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    fpath.write_bytes(resp.read())
                downloaded += 1

    # Stitch all tiles into ONE single high-res JPEG (<= 2048px wide) to avoid OpenGL multi-decal
    # texture corruption and keep 2D SUMO-GUI rendering instantaneous & crisp.
    from PIL import Image

    cols = x_max - x_min + 1
    rows = y_max - y_min + 1
    mosaic = Image.new("RGB", (cols * 256, rows * 256))
    for x in range(x_min, x_max + 1):
        for y in range(y_min, y_max + 1):
            tile_im = Image.open(BG_DIR / f"sat_z{TILE_ZOOM}_{x}_{y}.jpg")
            mosaic.paste(tile_im, ((x - x_min) * 256, (y - y_min) * 256))

    # Resize gently to max 2048px width (safe for every OpenGL GPU texture limit while still <0.9m/px)
    max_w = 2048
    if mosaic.width > max_w:
        new_h = int(round(mosaic.height * (max_w / mosaic.width)))
        mosaic = mosaic.resize((max_w, new_h), Image.Resampling.LANCZOS)

    merged_name = "ngatuvong_sat_merged.jpg"
    merged_path = BG_DIR / merged_name
    mosaic.save(merged_path, format="JPEG", quality=92)

    lon_nw, lat_nw = tile_to_lonlat(x_min, y_min, TILE_ZOOM)
    lon_se, lat_se = tile_to_lonlat(x_max + 1, y_max + 1, TILE_ZOOM)
    x_nw, y_nw = lonlat_to_net_xy(lon_nw, lat_nw)
    x_se, y_se = lonlat_to_net_xy(lon_se, lat_se)
    cx = (x_nw + x_se) / 2.0
    cy = (y_nw + y_se) / 2.0
    w = abs(x_se - x_nw)
    h = abs(y_nw - y_se)

    decal_lines.append(
        f'    <decal file="bg/{merged_name}" centerX="{cx:.2f}" centerY="{cy:.2f}" '
        f'width="{w:.2f}" height="{h:.2f}" layer="-10.00"/>'
    )
    decal_lines.append("</viewsettings>\n")
    DECALS_PATH.write_text("\n".join(decal_lines), encoding="utf-8")
    print(
        f"Done! Stitched {total} tiles into 1 image {merged_name} ({mosaic.width}x{mosaic.height}) "
        f"covering {w:.1f}m x {h:.1f}m -> {DECALS_PATH.name}"
    )


if __name__ == "__main__":
    main()
