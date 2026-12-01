"""Script to build SUMO network and traffic light programs for 4-way mixed traffic intersection.

Asymmetric geometry: Major Arterial (North-South, 5x5) and Minor Collector (East-West, 3x3).
Dedicated lanes on all approaches (16 incoming, 16 outgoing, 16 signal links 0..15):
  - N/S (N2J0, S2J0, J02N, J02S): 5 lanes (_0 right, _1.._3 straight, _4 left)
  - E/W (E2J0, W2J0, J02E, J02W): 3 lanes (_0 right, _1 straight, _2 left)
Supports Right Turn On Red (RTOR) via SUMO 's' signal state on right-turn links [0, 5, 8, 13]
and two tlLogic programIDs:
  - split_4phase:     0 NORTH_ALL, 1 WEST_ALL, 2 SOUTH_ALL, 3 EAST_ALL
  - symmetric_4phase: 0 NS_STRAIGHT, 1 NS_LEFT, 2 EW_STRAIGHT, 3 EW_LEFT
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
    """Generate edge definitions: North-South 5 lanes, East-West 3 lanes, 400m branches."""
    return """<edges xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/edges_file.xsd">
    <!-- Major Arterial Inflow edges (5 lanes, length 400m, speed 16.67 m/s, width 3.2m) -->
    <edge id="N2J0" from="N" to="J0" numLanes="5" speed="16.67" width="3.2"/>
    <edge id="S2J0" from="S" to="J0" numLanes="5" speed="16.67" width="3.2"/>

    <!-- Minor Collector Inflow edges (3 lanes, length 400m, speed 16.67 m/s, width 3.2m) -->
    <edge id="E2J0" from="E" to="J0" numLanes="3" speed="16.67" width="3.2"/>
    <edge id="W2J0" from="W" to="J0" numLanes="3" speed="16.67" width="3.2"/>

    <!-- Major Arterial Outflow edges (5 lanes, length 400m, speed 16.67 m/s, width 3.2m) -->
    <edge id="J02N" from="J0" to="N" numLanes="5" speed="16.67" width="3.2"/>
    <edge id="J02S" from="J0" to="S" numLanes="5" speed="16.67" width="3.2"/>

    <!-- Minor Collector Outflow edges (3 lanes, length 400m, speed 16.67 m/s, width 3.2m) -->
    <edge id="J02E" from="J0" to="E" numLanes="3" speed="16.67" width="3.2"/>
    <edge id="J02W" from="J0" to="W" numLanes="3" speed="16.67" width="3.2"/>
</edges>
"""


def generate_connections() -> str:
    """Generate dedicated-lane connections for 5x3 intersection.

    Total 16 connections (linkIndex 0..15 clockwise N -> E -> S -> W):
      North (N2J0, 5 lanes): 0:R (lane 0->J02W_0), 1..3:S (lanes 1..3->J02S_1..3), 4:L (lane 4->J02E_2)
      East  (E2J0, 3 lanes): 5:R (lane 0->J02N_0), 6:S (lane 1->J02W_1), 7:L (lane 2->J02S_4)
      South (S2J0, 5 lanes): 8:R (lane 0->J02E_0), 9..11:S (lanes 1..3->J02N_1..3), 12:L (lane 4->J02W_2)
      West  (W2J0, 3 lanes): 13:R (lane 0->J02S_0), 14:S (lane 1->J02E_1), 15:L (lane 2->J02N_4)
    """
    return """<connections xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/connections_file.xsd">
    <!-- North (N2J0: 5 lanes -> dedicated R, 3x S, dedicated L) -->
    <connection from="N2J0" to="J02W" fromLane="0" toLane="0"/> <!-- Link 0: Right to West lane 0 -->
    <connection from="N2J0" to="J02S" fromLane="1" toLane="1"/> <!-- Link 1: Straight to South lane 1 -->
    <connection from="N2J0" to="J02S" fromLane="2" toLane="2"/> <!-- Link 2: Straight to South lane 2 -->
    <connection from="N2J0" to="J02S" fromLane="3" toLane="3"/> <!-- Link 3: Straight to South lane 3 -->
    <connection from="N2J0" to="J02E" fromLane="4" toLane="2"/> <!-- Link 4: Left to East lane 2 -->

    <!-- East (E2J0: 3 lanes -> dedicated R, dedicated S, dedicated L) -->
    <connection from="E2J0" to="J02N" fromLane="0" toLane="0"/> <!-- Link 5: Right to North lane 0 -->
    <connection from="E2J0" to="J02W" fromLane="1" toLane="1"/> <!-- Link 6: Straight to West lane 1 -->
    <connection from="E2J0" to="J02S" fromLane="2" toLane="4"/> <!-- Link 7: Left to South lane 4 -->

    <!-- South (S2J0: 5 lanes -> dedicated R, 3x S, dedicated L) -->
    <connection from="S2J0" to="J02E" fromLane="0" toLane="0"/> <!-- Link 8: Right to East lane 0 -->
    <connection from="S2J0" to="J02N" fromLane="1" toLane="1"/> <!-- Link 9: Straight to North lane 1 -->
    <connection from="S2J0" to="J02N" fromLane="2" toLane="2"/> <!-- Link 10: Straight to North lane 2 -->
    <connection from="S2J0" to="J02N" fromLane="3" toLane="3"/> <!-- Link 11: Straight to North lane 3 -->
    <connection from="S2J0" to="J02W" fromLane="4" toLane="2"/> <!-- Link 12: Left to West lane 2 -->

    <!-- West (W2J0: 3 lanes -> dedicated R, dedicated S, dedicated L) -->
    <connection from="W2J0" to="J02S" fromLane="0" toLane="0"/> <!-- Link 13: Right to South lane 0 -->
    <connection from="W2J0" to="J02E" fromLane="1" toLane="1"/> <!-- Link 14: Straight to East lane 1 -->
    <connection from="W2J0" to="J02N" fromLane="2" toLane="4"/> <!-- Link 15: Left to North lane 4 -->
</connections>
"""


def generate_tllogic() -> str:
    """Generate split_4phase and symmetric_4phase tlLogic programs with RTOR 's' on [0, 5, 8, 13].

    Link indices (16 links total):
      Links 0..4   (5 links): North (N2J0) -> [0: R, 1: S, 2: S, 3: S, 4: L]
      Links 5..7   (3 links): East  (E2J0) -> [5: R, 6: S, 7: L]
      Links 8..12  (5 links): South (S2J0) -> [8: R, 9: S, 10: S, 11: S, 12: L]
      Links 13..15 (3 links): West  (W2J0) -> [13: R, 14: S, 15: L]
    """
    return """<tlLogics xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/tllogic_file.xsd">
    <tlLogic id="J0" type="static" programID="split_4phase" offset="0">
        <!-- Action 0: NORTH_ALL Green (G 0..4, RTOR s 5,8,13) -->
        <phase duration="25" state="GGGGGsrrsrrrrsrr"/>
        <!-- Action 0 Yellow (3s) -->
        <phase duration="3"  state="yyyyysrrsrrrrsrr"/>
        <!-- Action 1: WEST_ALL Green (G 13..15, RTOR s 0,5,8) -->
        <phase duration="20" state="srrrrsrrsrrrrGGG"/>
        <!-- Action 1 Yellow (3s) -->
        <phase duration="3"  state="srrrrsrrsrrrryyy"/>
        <!-- Action 2: SOUTH_ALL Green (G 8..12, RTOR s 0,5,13) -->
        <phase duration="25" state="srrrrsrrGGGGGsrr"/>
        <!-- Action 2 Yellow (3s) -->
        <phase duration="3"  state="srrrrsrryyyyysrr"/>
        <!-- Action 3: EAST_ALL Green (G 5..7, RTOR s 0,8,13) -->
        <phase duration="20" state="srrrrGGGsrrrrsrr"/>
        <!-- Action 3 Yellow (3s) -->
        <phase duration="3"  state="srrrryyysrrrrsrr"/>
    </tlLogic>

    <tlLogic id="J0" type="static" programID="symmetric_4phase" offset="0">
        <!-- Action 0: NS_STRAIGHT Green (G 0..3,8..11, RTOR s 5,13) -->
        <phase duration="30" state="GGGGrsrrGGGGrsrr"/>
        <!-- Action 0 Yellow (3s) -->
        <phase duration="3"  state="yyyyrsrryyyyrsrr"/>
        <!-- Action 1: NS_LEFT Green (G 4,12, RTOR s 0,5,8,13) -->
        <phase duration="15" state="srrrGsrrsrrrGsrr"/>
        <!-- Action 1 Yellow (3s) -->
        <phase duration="3"  state="srrrysrrsrrrysrr"/>
        <!-- Action 2: EW_STRAIGHT Green (G 5,6,13,14, RTOR s 0,8) -->
        <phase duration="20" state="srrrrGGrsrrrrGGr"/>
        <!-- Action 2 Yellow (3s) -->
        <phase duration="3"  state="srrrryyrsrrrryyr"/>
        <!-- Action 3: EW_LEFT Green (G 7,15, RTOR s 0,5,8,13) -->
        <phase duration="20" state="srrrrsrGsrrrrsrG"/>
        <!-- Action 3 Yellow (3s) -->
        <phase duration="3"  state="srrrrsrysrrrrsry"/>
    </tlLogic>
</tlLogics>
"""


def inspect_net_connections(net_file: str) -> None:
    """Parse generated .net.xml and verify all 16 traffic light connections, RTOR indices, and tlLogics."""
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

    right_turn_indices = [c[0] for c in tls_conns if c[5] == "r"]
    print(f"Right-turn (dir='r') link indices: {right_turn_indices}")
    assert right_turn_indices == [0, 5, 8, 13], (
        f"Expected right-turn links at [0, 5, 8, 13], got {right_turn_indices}!"
    )

    programs_found: list[str] = []
    for tl in root.findall("tlLogic"):
        if tl.get("id") == "J0":
            prog_id = tl.get("programID", "")
            programs_found.append(prog_id)
            print(f"  Program '{prog_id}':")
            phases = tl.findall("phase")
            assert len(phases) == 8, f"Program '{prog_id}' has {len(phases)} phases, expected 8!"
            for i, p in enumerate(phases):
                state = p.get("state", "")
                dur = p.get("duration", "")
                print(f"    Phase {i} (duration {dur:>2}s): state = '{state}' (len={len(state)})")
                assert len(state) == 16, (
                    f"Program '{prog_id}' Phase {i} state '{state}' length is {len(state)}, expected 16!"
                )

    assert "split_4phase" in programs_found, f"Missing split_4phase in {programs_found}"
    assert "symmetric_4phase" in programs_found, f"Missing symmetric_4phase in {programs_found}"
    print("=" * 80 + "\n")


def build_network() -> None:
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

    inspect_net_connections(net_file)


if __name__ == "__main__":
    build_network()
