"""Build GUI viewsettings (2D Satellite & 3D OSG) and launch Ngã tư Vọng 3-level SUMO simulation.

Usage examples:
  # Open 3D OpenSceneGraph (OSG) view with satellite background, 3D buildings, 3 levels & trains
  python extension_ngatuvong/run_ngatuvong_gui.py --mode 3d

  # Open crisp 2D top-down view overlaid on 1:1 Esri satellite imagery
  python extension_ngatuvong/run_ngatuvong_gui.py --mode 2d

  # Headless verification run (checks collisions, teleports, throughput across all 3 levels)
  python extension_ngatuvong/run_ngatuvong_gui.py --headless --end 1800
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SUMOCFG_PATH = BASE_DIR / "ngatuvong_3d.sumocfg"
DECALS_PATH = BASE_DIR / "bg" / "bg_decals.xml"
GUI_2D_PATH = BASE_DIR / "gui_2d_satellite.xml"
GUI_2D_CLEAN_PATH = BASE_DIR / "gui_2d_clean.xml"
GUI_3D_PATH = BASE_DIR / "gui_3d_osg.xml"

# Exact center of Ngã tư Vọng in ngatuvong_3d.net.xml
CENTER_X = 1516.0
CENTER_Y = 1173.0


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


def generate_gui_presets() -> None:
    """Create 2D satellite (1 stitched image), 2D clean (no decal), and 3D OSG viewsettings."""
    decal_snippets: list[str] = []
    if DECALS_PATH.exists():
        root = ET.parse(DECALS_PATH).getroot()
        for dec in root.findall("decal"):
            decal_snippets.append("    " + ET.tostring(dec, encoding="unicode"))

    decals_block = "\n".join(decal_snippets)

    # 2D Satellite Preset: top-down centered on Ngã tư Vọng with 1 merged JPEG decal
    gui_2d = f"""<viewsettings>
    <scheme name="real world"/>
    <delay value="40"/>
    <viewport zoom="600" x="{CENTER_X:.1f}" y="{CENTER_Y:.1f}"/>
{decals_block}
</viewsettings>
"""
    GUI_2D_PATH.write_text(gui_2d, encoding="utf-8")

    # 2D Clean Preset (no satellite decal — identical structure to Thesis II main GUI)
    gui_2d_clean = f"""<viewsettings>
    <scheme name="real world"/>
    <delay value="40"/>
    <viewport zoom="600" x="{CENTER_X:.1f}" y="{CENTER_Y:.1f}"/>
</viewsettings>
"""
    GUI_2D_CLEAN_PATH.write_text(gui_2d_clean, encoding="utf-8")

    # 3D OSG Preset: NO 2D decals (avoids OSG ground-plane artifacts), verified SW camera looking down at all 3 levels
    gui_3d = f"""<viewsettings type="osg">
    <scheme name="real world"/>
    <delay value="40"/>
    <viewport x="{CENTER_X - 156.0:.1f}" y="{CENTER_Y - 153.0:.1f}" z="110.0" centerX="{CENTER_X:.1f}" centerY="{CENTER_Y:.1f}" centerZ="7.0"/>
</viewsettings>
"""
    GUI_3D_PATH.write_text(gui_3d, encoding="utf-8")
    print(
        f"Wrote GUI presets: {GUI_2D_PATH.name} ({len(decal_snippets)} merged decal), "
        f"{GUI_2D_CLEAN_PATH.name} (no decal), and {GUI_3D_PATH.name} (3D OSG)."
    )


def run_headless_verification(end_time: int) -> int:
    """Run headless SUMO verification and report collisions, teleports, and arrivals."""
    sumo_bin = find_sumo_tool("sumo")
    stats_out = BASE_DIR / "results_verify_stats.xml"
    cmd = [
        sumo_bin,
        "-c", str(SUMOCFG_PATH),
        "--end", str(end_time),
        "--statistic-output", str(stats_out),
        "--duration-log.statistics", "true",
        "--no-step-log", "true",
    ]
    print(f"Running headless SUMO verification ({end_time}s) ...")
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(BASE_DIR))
    print(res.stdout)
    if res.stderr.strip():
        print("STDERR/WARNINGS:\n", res.stderr[:2500])
    if res.returncode != 0:
        raise RuntimeError(f"SUMO failed with code {res.returncode}")

    if stats_out.exists():
        sroot = ET.parse(stats_out).getroot()
        veh = sroot.find("vehicles")
        tel = sroot.find("teleports")
        saf = sroot.find("safety")
        vts = sroot.find("vehicleTripStatistics")
        print("=== VERIFICATION SUMMARY ===")
        if veh is not None:
            print("Vehicles:", veh.attrib)
        if tel is not None:
            print("Teleports:", tel.attrib)
        if saf is not None:
            print("Safety:", saf.attrib)
        if vts is not None:
            print("TripStats:", vts.attrib)
    return 0


def launch_gui(mode: str, delay: int, auto_start: bool, no_bg: bool = False) -> None:
    """Launch sumo-gui in 2D satellite, 2D clean, or 3D OpenSceneGraph mode."""
    sumo_gui = find_sumo_tool("sumo-gui")
    if mode == "3d":
        settings_file = GUI_3D_PATH
    elif no_bg:
        settings_file = GUI_2D_CLEAN_PATH
    else:
        settings_file = GUI_2D_PATH
    cmd = [
        sumo_gui,
        "-c", str(SUMOCFG_PATH),
        "--gui-settings-file", str(settings_file),
        "--delay", str(delay),
    ]
    if mode == "3d":
        cmd.append("--osg-view")
    if auto_start:
        cmd.append("--start")
    print(f"Launching SUMO-GUI ({mode.upper()}{', no-bg' if no_bg else ''}): {' '.join(cmd)}")
    subprocess.Popen(cmd, cwd=str(BASE_DIR))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ngã tư Vọng 3-level 3D SUMO launcher & verifier.")
    parser.add_argument("--mode", choices=["3d", "2d"], default="3d", help="GUI view mode (default: 3d OSG).")
    parser.add_argument("--delay", type=int, default=60, help="GUI step delay in ms (default: 60).")
    parser.add_argument("--paused", action="store_true", help="Open SUMO-GUI paused instead of auto-starting.")
    parser.add_argument("--no-bg", action="store_true", help="Disable satellite background decal in 2D mode.")
    parser.add_argument("--presets-only", action="store_true", help="Only regenerate GUI preset XML files.")
    parser.add_argument("--headless", action="store_true", help="Run headless verification without GUI.")
    parser.add_argument("--end", type=int, default=1800, help="End time for headless verification (default: 1800s).")
    args = parser.parse_args()

    generate_gui_presets()
    if args.presets_only:
        return
    if args.headless:
        run_headless_verification(args.end)
    else:
        launch_gui(mode=args.mode, delay=args.delay, auto_start=(not args.paused), no_bg=args.no_bg)


if __name__ == "__main__":
    main()
