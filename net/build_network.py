"""Script to build SUMO network and traffic light program for 4-way mixed traffic intersection.
Asymmetric geometry: Major Arterial (North-South, 5x5) and Minor Collector (East-West, 2x2).
Supports Right Turn On Red (RTOR) via SUMO 's' signal state on right-turn links [0, 5, 9, 14]
and Split-Phasing (EAST_ALL, WEST_ALL) for the shared East-West lanes.
"""

from __future__ import annotations

import os
import subprocess
import sys
import xml.etree.ElementTree as ET


def generate_nodes() -> str:
    """Generate node definitions for 4-way intersection with 400m approach branches."""
    return """<nodes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/nodes_file.xsd">
    <node id="J0" x="0.0" y="0.0" type="traffic_light"/>
    <node id="N" x="0.0" y="400.0" type="priority"/>
    <node id="S" x="0.0" y="-400.0" type="priority"/>
    <node id="E" x="400.0" y="0.0" type="priority"/>
    <node id="W" x="-400.0" y="0.0" type="priority"/>
</nodes>
"""


def generate_edges() -> str:
    """Generate edge definitions: North-South 5 lanes, East-West 2 lanes, 400m branches."""
    return """<edges xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/edges_file.xsd">
    <!-- Major Arterial Inflow edges (5 lanes, length 400m, speed 16.67 m/s, width 3.2m) -->
    <edge id="N2J0" from="N" to="J0" numLanes="5" speed="16.67" width="3.2"/>
    <edge id="S2J0" from="S" to="J0" numLanes="5" speed="16.67" width="3.2"/>

    <!-- Minor Collector Inflow edges (2 lanes, length 400m, speed 16.67 m/s, width 3.2m) -->
    <edge id="E2J0" from="E" to="J0" numLanes="2" speed="16.67" width="3.2"/>
    <edge id="W2J0" from="W" to="J0" numLanes="2" speed="16.67" width="3.2"/>

    <!-- Major Arterial Outflow edges (5 lanes, length 400m, speed 16.67 m/s, width 3.2m) -->
    <edge id="J02N" from="J0" to="N" numLanes="5" speed="16.67" width="3.2"/>
    <edge id="J02S" from="J0" to="S" numLanes="5" speed="16.67" width="3.2"/>

    <!-- Minor Collector Outflow edges (2 lanes, length 400m, speed 16.67 m/s, width 3.2m) -->
    <edge id="J02E" from="J0" to="E" numLanes="2" speed="16.67" width="3.2"/>
    <edge id="J02W" from="J0" to="W" numLanes="2" speed="16.67" width="3.2"/>
</edges>
"""


def generate_connections() -> str:
    """Generate connections for asymmetric 5x5 (NS) and 2x2 (EW) intersection.

    Total 18 connections (linkIndex 0..17 clockwise N -> E -> S -> W):
      North (N2J0, 5 lanes): 0:R (lane 0), 1..3:S (lanes 1..3), 4:L (lane 4)
      East  (E2J0, 2 lanes): 5:R (lane 0), 6:S (lane 0), 7:S (lane 1), 8:L (lane 1)
      South (S2J0, 5 lanes): 9:R (lane 0), 10..12:S (lanes 1..3), 13:L (lane 4)
      West  (W2J0, 2 lanes): 14:R (lane 0), 15:S (lane 0), 16:S (lane 1), 17:L (lane 1)
    """
    return """<connections xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/connections_file.xsd">
    <!-- North (N2J0: 5 lanes -> dedicated R, 3x S, dedicated L) -->
    <connection from="N2J0" to="J02W" fromLane="0" toLane="0"/> <!-- Link 0: Right to West lane 0 -->
    <connection from="N2J0" to="J02S" fromLane="1" toLane="1"/> <!-- Link 1: Straight to South lane 1 -->
    <connection from="N2J0" to="J02S" fromLane="2" toLane="2"/> <!-- Link 2: Straight to South lane 2 -->
    <connection from="N2J0" to="J02S" fromLane="3" toLane="3"/> <!-- Link 3: Straight to South lane 3 -->
    <connection from="N2J0" to="J02E" fromLane="4" toLane="1"/> <!-- Link 4: Left to East lane 1 -->

    <!-- South (S2J0: 5 lanes -> dedicated R, 3x S, dedicated L) -->
    <connection from="S2J0" to="J02E" fromLane="0" toLane="0"/> <!-- Link 9: Right to East lane 0 -->
    <connection from="S2J0" to="J02N" fromLane="1" toLane="1"/> <!-- Link 10: Straight to North lane 1 -->
    <connection from="S2J0" to="J02N" fromLane="2" toLane="2"/> <!-- Link 11: Straight to North lane 2 -->
    <connection from="S2J0" to="J02N" fromLane="3" toLane="3"/> <!-- Link 12: Straight to North lane 3 -->
    <connection from="S2J0" to="J02W" fromLane="4" toLane="1"/> <!-- Link 13: Left to West lane 1 -->

    <!-- East (E2J0: 2 lanes -> lane 0 R+S, lane 1 S+L) -->
    <connection from="E2J0" to="J02N" fromLane="0" toLane="0"/> <!-- Link 5: Right to North lane 0 -->
    <connection from="E2J0" to="J02W" fromLane="0" toLane="0"/> <!-- Link 6: Straight to West lane 0 -->
    <connection from="E2J0" to="J02W" fromLane="1" toLane="1"/> <!-- Link 7: Straight to West lane 1 -->
    <connection from="E2J0" to="J02S" fromLane="1" toLane="4"/> <!-- Link 8: Left to South lane 4 -->

    <!-- West (W2J0: 2 lanes -> lane 0 R+S, lane 1 S+L) -->
    <connection from="W2J0" to="J02S" fromLane="0" toLane="0"/> <!-- Link 14: Right to South lane 0 -->
    <connection from="W2J0" to="J02E" fromLane="0" toLane="0"/> <!-- Link 15: Straight to East lane 0 -->
    <connection from="W2J0" to="J02E" fromLane="1" toLane="1"/> <!-- Link 16: Straight to East lane 1 -->
    <connection from="W2J0" to="J02N" fromLane="1" toLane="4"/> <!-- Link 17: Left to North lane 4 -->
</connections>
"""


def generate_tllogic() -> str:
    """Generate 8-phase traffic light logic with Split-Phasing (EAST_ALL, WEST_ALL) and RTOR 's'.

    Link indices (18 links total):
      Links 0..4   (5 links): North (N2J0) -> [0: R, 1: S, 2: S, 3: S, 4: L]
      Links 5..8   (4 links): East  (E2J0) -> [5: R, 6: S, 7: S, 8: L]
      Links 9..13  (5 links): South (S2J0) -> [9: R, 10: S, 11: S, 12: S, 13: L]
      Links 14..17 (4 links): West  (W2J0) -> [14: R, 15: S, 16: S, 17: L]

    Phase states (18 characters, RTOR 's' on right-turn links [0, 5, 9, 14] during red):
      Phase 0 (38s): NS_STRAIGHT Green  -> "GGGGrsrrrGGGGrsrrr"
      Phase 1 (3s):  NS_STRAIGHT Yellow -> "yyyyrsrrryyyyrsrrr"
      Phase 2 (15s): NS_LEFT Green      -> "srrrGsrrrsrrrGsrrr"
      Phase 3 (3s):  NS_LEFT Yellow     -> "srrrysrrrsrrrysrrr"
      Phase 4 (20s): EAST_ALL Green     -> "srrrrGGGGsrrrrsrrr"
      Phase 5 (3s):  EAST_ALL Yellow    -> "srrrryyyysrrrrsrrr"
      Phase 6 (20s): WEST_ALL Green     -> "srrrrsrrrsrrrrGGGG"
      Phase 7 (3s):  WEST_ALL Yellow    -> "srrrrsrrrsrrrryyyy"
    """
    return """<tlLogics xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/tllogic_file.xsd">
    <tlLogic id="J0" type="static" programID="0" offset="0">
        <!-- Phase 0: North-South Straight Green (38s) + RTOR on E/W -->
        <phase duration="38" state="GGGGrsrrrGGGGrsrrr"/>
        <!-- Phase 1: North-South Straight Yellow (3s) + RTOR on E/W -->
        <phase duration="3"  state="yyyyrsrrryyyyrsrrr"/>
        <!-- Phase 2: North-South Left Turn Green (15s) + RTOR on all right turns -->
        <phase duration="15" state="srrrGsrrrsrrrGsrrr"/>
        <!-- Phase 3: North-South Left Yellow (3s) + RTOR on all right turns -->
        <phase duration="3"  state="srrrysrrrsrrrysrrr"/>
        <!-- Phase 4: East-All Split-Phase Green (20s) + RTOR on N/S/W -->
        <phase duration="20" state="srrrrGGGGsrrrrsrrr"/>
        <!-- Phase 5: East-All Split-Phase Yellow (3s) + RTOR on N/S/W -->
        <phase duration="3"  state="srrrryyyysrrrrsrrr"/>
        <!-- Phase 6: West-All Split-Phase Green (20s) + RTOR on N/E/S -->
        <phase duration="20" state="srrrrsrrrsrrrrGGGG"/>
        <!-- Phase 7: West-All Split-Phase Yellow (3s) + RTOR on N/E/S -->
        <phase duration="3"  state="srrrrsrrrsrrrryyyy"/>
    </tlLogic>
</tlLogics>
"""


def inspect_net_connections(net_file: str):
    """Parse generated .net.xml and verify all 18 traffic light connections and RTOR indices."""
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
    assert len(tls_conns) == 18, f"Expected 18 signal links, got {len(tls_conns)}!"

    right_turn_indices = [c[0] for c in tls_conns if c[5] == "r"]
    print(f"Right-turn (dir='r') link indices: {right_turn_indices}")
    assert right_turn_indices == [0, 5, 9, 14], (
        f"Expected right-turn links at [0, 5, 9, 14], got {right_turn_indices}!"
    )

    # Verify tlLogic phase state length
    for tl in root.findall("tlLogic"):
        if tl.get("id") == "J0":
            for i, p in enumerate(tl.findall("phase")):
                state = p.get("state", "")
                dur = p.get("duration", "")
                print(f"  Phase {i} (duration {dur:>2}s): state = '{state}' (len={len(state)})")
                assert len(state) == 18, f"Phase {i} state '{state}' length is {len(state)}, expected 18!"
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
