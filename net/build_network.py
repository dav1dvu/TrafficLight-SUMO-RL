"""Script to build SUMO network and traffic light program for 4-way mixed traffic intersection.
Asymmetric geometry: Major Arterial (North-South, 4x4) and Minor Collector (East-West, 2x2).
Complies with python-pro and architecture-patterns standards.
"""

from __future__ import annotations

import os
import subprocess
import sys
import xml.etree.ElementTree as ET


def generate_nodes() -> str:
    """Generate node definitions for 4-way intersection."""
    return """<nodes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/nodes_file.xsd">
    <node id="J0" x="0.0" y="0.0" type="traffic_light"/>
    <node id="N" x="0.0" y="100.0" type="priority"/>
    <node id="S" x="0.0" y="-100.0" type="priority"/>
    <node id="E" x="100.0" y="0.0" type="priority"/>
    <node id="W" x="-100.0" y="0.0" type="priority"/>
</nodes>
"""


def generate_edges() -> str:
    """Generate edge definitions: North-South 4 lanes, East-West 2 lanes."""
    return """<edges xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/edges_file.xsd">
    <!-- Major Arterial Inflow edges (4 lanes, length 100m, speed 16.67 m/s, width 3.2m) -->
    <edge id="N2J0" from="N" to="J0" numLanes="4" speed="16.67" width="3.2"/>
    <edge id="S2J0" from="S" to="J0" numLanes="4" speed="16.67" width="3.2"/>

    <!-- Minor Collector Inflow edges (2 lanes, length 100m, speed 16.67 m/s, width 3.2m) -->
    <edge id="E2J0" from="E" to="J0" numLanes="2" speed="16.67" width="3.2"/>
    <edge id="W2J0" from="W" to="J0" numLanes="2" speed="16.67" width="3.2"/>

    <!-- Major Arterial Outflow edges (4 lanes, length 100m, speed 16.67 m/s, width 3.2m) -->
    <edge id="J02N" from="J0" to="N" numLanes="4" speed="16.67" width="3.2"/>
    <edge id="J02S" from="J0" to="S" numLanes="4" speed="16.67" width="3.2"/>

    <!-- Minor Collector Outflow edges (2 lanes, length 100m, speed 16.67 m/s, width 3.2m) -->
    <edge id="J02E" from="J0" to="E" numLanes="2" speed="16.67" width="3.2"/>
    <edge id="J02W" from="J0" to="W" numLanes="2" speed="16.67" width="3.2"/>
</edges>
"""


def generate_connections() -> str:
    """Generate connections for asymmetric 4x4 (NS) and 2x2 (EW) intersection.

    Total 16 connections:
      North: 5 connections (Lane 0 -> R, S; Lane 1 -> S; Lane 2 -> S; Lane 3 -> L)
      South: 5 connections (Lane 0 -> R, S; Lane 1 -> S; Lane 2 -> S; Lane 3 -> L)
      East:  3 connections (Lane 0 -> R, S; Lane 1 -> L)
      West:  3 connections (Lane 0 -> R, S; Lane 1 -> L)
    """
    return """<connections xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/connections_file.xsd">
    <!-- North (N2J0: 4 lanes) -->
    <connection from="N2J0" to="J02W" fromLane="0" toLane="0"/> <!-- Right to West lane 0 -->
    <connection from="N2J0" to="J02S" fromLane="0" toLane="0"/> <!-- Straight to South lane 0 -->
    <connection from="N2J0" to="J02S" fromLane="1" toLane="1"/> <!-- Straight to South lane 1 -->
    <connection from="N2J0" to="J02S" fromLane="2" toLane="2"/> <!-- Straight to South lane 2 -->
    <connection from="N2J0" to="J02E" fromLane="3" toLane="1"/> <!-- Left to East lane 1 -->

    <!-- South (S2J0: 4 lanes) -->
    <connection from="S2J0" to="J02E" fromLane="0" toLane="0"/> <!-- Right to East lane 0 -->
    <connection from="S2J0" to="J02N" fromLane="0" toLane="0"/> <!-- Straight to North lane 0 -->
    <connection from="S2J0" to="J02N" fromLane="1" toLane="1"/> <!-- Straight to North lane 1 -->
    <connection from="S2J0" to="J02N" fromLane="2" toLane="2"/> <!-- Straight to North lane 2 -->
    <connection from="S2J0" to="J02W" fromLane="3" toLane="1"/> <!-- Left to West lane 1 -->

    <!-- East (E2J0: 2 lanes) -->
    <connection from="E2J0" to="J02N" fromLane="0" toLane="0"/> <!-- Right to North lane 0 -->
    <connection from="E2J0" to="J02W" fromLane="0" toLane="0"/> <!-- Straight to West lane 0 -->
    <connection from="E2J0" to="J02S" fromLane="1" toLane="2"/> <!-- Left to South lane 2 (làn trong sát dải phân cách) -->

    <!-- West (W2J0: 2 lanes) -->
    <connection from="W2J0" to="J02S" fromLane="0" toLane="0"/> <!-- Right to South lane 0 -->
    <connection from="W2J0" to="J02E" fromLane="0" toLane="0"/> <!-- Straight to East lane 0 -->
    <connection from="W2J0" to="J02N" fromLane="1" toLane="2"/> <!-- Left to North lane 2 (làn trong sát dải phân cách) -->
</connections>
"""


def generate_tllogic() -> str:
    """Generate 8-phase traffic light logic (4 green phases + 4 yellow transitions).

    Link indices (16 links total):
      Links 0..4 (5 links): North (N2J0) -> [0: R, 1: S, 2: S, 3: S, 4: L]
      Links 5..7 (3 links): East (E2J0)   -> [5: R, 6: S, 7: L]
      Links 8..12 (5 links): South (S2J0) -> [8: R, 9: S, 10: S, 11: S, 12: L]
      Links 13..15 (3 links): West (W2J0) -> [13: R, 14: S, 15: L]

    Phase states (16 characters):
      Phase 0 (30s): NS-Straight Green -> "GGGGrrrrGGGGrrrr"
      Phase 1 (3s):  NS-Straight Yellow -> "yyyyrrrryyyyrrrr"
      Phase 2 (20s): NS-Left Turn Green -> "rrrrGrrrrrrrGrrr"
      Phase 3 (3s):  NS-Left Yellow      -> "rrrryrrrrrrryrrr"
      Phase 4 (30s): EW-Straight Green -> "rrrrrGGrrrrrrGGr"
      Phase 5 (3s):  EW-Straight Yellow -> "rrrrryyrrrrrryyr"
      Phase 6 (20s): EW-Left Turn Green -> "rrrrrrrGrrrrrrrG"
      Phase 7 (3s):  EW-Left Yellow      -> "rrrrrrryrrrrrrry"
    """
    return """<tlLogics xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/tllogic_file.xsd">
    <tlLogic id="J0" type="static" programID="0" offset="0">
        <!-- Phase 0: North-South Straight Green (30s) -->
        <phase duration="30" state="GGGGrrrrGGGGrrrr"/>
        <!-- Phase 1: North-South Straight Yellow (3s) -->
        <phase duration="3"  state="yyyyrrrryyyyrrrr"/>
        <!-- Phase 2: North-South Left Turn Green (20s) -->
        <phase duration="20" state="rrrrGrrrrrrrGrrr"/>
        <!-- Phase 3: North-South Left Yellow (3s) -->
        <phase duration="3"  state="rrrryrrrrrrryrrr"/>
        <!-- Phase 4: East-West Straight Green (30s) -->
        <phase duration="30" state="rrrrrGGrrrrrrGGr"/>
        <!-- Phase 5: East-West Straight Yellow (3s) -->
        <phase duration="3"  state="rrrrryyrrrrrryyr"/>
        <!-- Phase 6: East-West Left Turn Green (20s) -->
        <phase duration="20" state="rrrrrrrGrrrrrrrG"/>
        <!-- Phase 7: East-West Left Yellow (3s) -->
        <phase duration="3"  state="rrrrrrryrrrrrrry"/>
    </tlLogic>
</tlLogics>
"""


def inspect_net_connections(net_file: str):
    """Parse generated .net.xml and display all traffic light connections with linkIndex."""
    tree = ET.parse(net_file)
    root = tree.getroot()

    print("\n" + "=" * 80)
    print("VERIFICATION: TRAFFIC LIGHT LINK INDICES AT J0 (intersection.net.xml)")
    print("=" * 80)
    print(f"{'linkIndex':<11} | {'fromEdge':<10} | {'fromLane':<8} | {'toEdge':<10} | {'toLane':<8} | {'dir':<6} | {'tl':<6}")
    print("-" * 80)

    tls_conns = []
    for conn in root.findall("connection"):
        if conn.get("tl") == "J0":
            link_idx = int(conn.get("linkIndex", -1))
            from_edge = conn.get("from", "")
            from_lane = conn.get("fromLane", "")
            to_edge = conn.get("to", "")
            to_lane = conn.get("toLane", "")
            direction = conn.get("dir", "")
            tl_id = conn.get("tl", "")
            tls_conns.append((link_idx, from_edge, from_lane, to_edge, to_lane, direction, tl_id))

    tls_conns.sort(key=lambda x: x[0])
    for c in tls_conns:
        print(f"{c[0]:<11} | {c[1]:<10} | {c[2]:<8} | {c[3]:<10} | {c[4]:<8} | {c[5]:<6} | {c[6]:<6}")

    print("-" * 80)
    print(f"Total verified signal links at J0: {len(tls_conns)}")
    assert len(tls_conns) == 16, f"Expected 16 signal links, got {len(tls_conns)}!"

    # Verify tlLogic phase state length
    for tl in root.findall("tlLogic"):
        if tl.get("id") == "J0":
            for i, p in enumerate(tl.findall("phase")):
                state = p.get("state", "")
                dur = p.get("duration", "")
                print(f"  Phase {i} (duration {dur:>2}s): state = '{state}' (len={len(state)})")
                assert len(state) == 16, f"Phase {i} state '{state}' length is {len(state)}, expected 16!"
    print("=" * 80 + "\n")


def build_network():
    """Build all network XML components and compile with netconvert."""
    net_dir = os.path.dirname(os.path.abspath(__file__))
    nod_file = os.path.join(net_dir, "intersection.nod.xml")
    edg_file = os.path.join(net_dir, "intersection.edg.xml")
    con_file = os.path.join(net_dir, "intersection.con.xml")
    tll_file = os.path.join(net_dir, "intersection.tll.xml")
    net_file = os.path.join(net_dir, "intersection.net.xml")

    with open(nod_file, "w", encoding="utf-8") as f:
        f.write(generate_nodes())
    with open(edg_file, "w", encoding="utf-8") as f:
        f.write(generate_edges())
    with open(con_file, "w", encoding="utf-8") as f:
        f.write(generate_connections())
    with open(tll_file, "w", encoding="utf-8") as f:
        f.write(generate_tllogic())

    cmd = [
        "netconvert",
        f"--node-files={nod_file}",
        f"--edge-files={edg_file}",
        f"--connection-files={con_file}",
        f"--tllogic-files={tll_file}",
        f"--output-file={net_file}",
        "--no-turnarounds=true",
        "--junctions.corner-detail=5",
        "--rectangular-lane-cut=true",
    ]
    print(f"Building SUMO network with command: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("netconvert failed:", result.stderr, file=sys.stderr)
        sys.exit(1)
    print("netconvert succeeded! Generated:", net_file)

    # Automatically inspect and verify linkIndex integrity
    inspect_net_connections(net_file)


if __name__ == "__main__":
    build_network()
