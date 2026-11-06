"""Script to build SUMO network and traffic light program for 4-way mixed traffic intersection.
Complies with python-pro and architecture-patterns standards.
"""

import os
import subprocess
import sys


def generate_nodes() -> str:
    return """<nodes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/nodes_file.xsd">
    <node id="J0" x="0.0" y="0.0" type="traffic_light"/>
    <node id="N" x="0.0" y="100.0" type="priority"/>
    <node id="S" x="0.0" y="-100.0" type="priority"/>
    <node id="E" x="100.0" y="0.0" type="priority"/>
    <node id="W" x="-100.0" y="0.0" type="priority"/>
</nodes>
"""


def generate_edges() -> str:
    # 4 inflow approaches (3 lanes each, length 100m, speed 16.67 m/s ~ 60 km/h, width 3.2m)
    # 4 outflow approaches (2 lanes each, length 100m, speed 16.67 m/s ~ 60 km/h, width 3.2m)
    return """<edges xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/edges_file.xsd">
    <!-- Inflow edges (3 lanes) -->
    <edge id="N2J0" from="N" to="J0" numLanes="3" speed="16.67" width="3.2"/>
    <edge id="S2J0" from="S" to="J0" numLanes="3" speed="16.67" width="3.2"/>
    <edge id="E2J0" from="E" to="J0" numLanes="3" speed="16.67" width="3.2"/>
    <edge id="W2J0" from="W" to="J0" numLanes="3" speed="16.67" width="3.2"/>

    <!-- Outflow edges (2 lanes) -->
    <edge id="J02N" from="J0" to="N" numLanes="2" speed="16.67" width="3.2"/>
    <edge id="J02S" from="J0" to="S" numLanes="2" speed="16.67" width="3.2"/>
    <edge id="J02E" from="J0" to="E" numLanes="2" speed="16.67" width="3.2"/>
    <edge id="J02W" from="J0" to="W" numLanes="2" speed="16.67" width="3.2"/>
</edges>
"""


def generate_connections() -> str:
    # Clear separation of lane functions (Phan tach ro rang):
    # Lane 0 (rightmost): Right turn (to outflow lane 0) + Straight (to outflow lane 0)
    # Lane 1 (middle): Straight (to outflow lane 1)
    # Lane 2 (leftmost): Dedicated Left turn (to outflow lane 1)
    # This prevents vehicle blocking across conflicting phases.
    return """<connections xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/connections_file.xsd">
    <!-- North incoming (N2J0) -->
    <connection from="N2J0" to="J02W" fromLane="0" toLane="0"/> <!-- Right -->
    <connection from="N2J0" to="J02S" fromLane="0" toLane="0"/> <!-- Straight right lane -->
    <connection from="N2J0" to="J02S" fromLane="1" toLane="1"/> <!-- Straight center lane -->
    <connection from="N2J0" to="J02E" fromLane="2" toLane="1"/> <!-- Left -->

    <!-- South incoming (S2J0) -->
    <connection from="S2J0" to="J02E" fromLane="0" toLane="0"/> <!-- Right -->
    <connection from="S2J0" to="J02N" fromLane="0" toLane="0"/> <!-- Straight right lane -->
    <connection from="S2J0" to="J02N" fromLane="1" toLane="1"/> <!-- Straight center lane -->
    <connection from="S2J0" to="J02W" fromLane="2" toLane="1"/> <!-- Left -->

    <!-- East incoming (E2J0) -->
    <connection from="E2J0" to="J02N" fromLane="0" toLane="0"/> <!-- Right -->
    <connection from="E2J0" to="J02W" fromLane="0" toLane="0"/> <!-- Straight right lane -->
    <connection from="E2J0" to="J02W" fromLane="1" toLane="1"/> <!-- Straight center lane -->
    <connection from="E2J0" to="J02S" fromLane="2" toLane="1"/> <!-- Left -->

    <!-- West incoming (W2J0) -->
    <connection from="W2J0" to="J02S" fromLane="0" toLane="0"/> <!-- Right -->
    <connection from="W2J0" to="J02E" fromLane="0" toLane="0"/> <!-- Straight right lane -->
    <connection from="W2J0" to="J02E" fromLane="1" toLane="1"/> <!-- Straight center lane -->
    <connection from="W2J0" to="J02N" fromLane="2" toLane="1"/> <!-- Left -->
</connections>
"""


def generate_tllogic() -> str:
    # 16 links at J0 in order of linkIndex:
    # Indices 0..3: North approach (0: Right, 1: Straight, 2: Straight, 3: Left)
    # Indices 4..7: East approach  (4: Right, 5: Straight, 6: Straight, 7: Left)
    # Indices 8..11: South approach (8: Right, 9: Straight, 10: Straight, 11: Left)
    # Indices 12..15: West approach (12: Right, 13: Straight, 14: Straight, 15: Left)
    #
    # 4 Green Phases + 4 Yellow Phases (3s each):
    # Phase 0: NS Straight (N, S straight + right green; left red): "GGGrrrrrGGGrrrrr"
    # Phase 1: NS Straight Yellow:                                   "yyyrrrrryyyrrrrr" (3s)
    # Phase 2: NS Left Turn (N, S left green; all others red):      "rrrGrrrrrrrGrrrr"
    # Phase 3: NS Left Yellow:                                       "rrryrrrrrrryrrrr" (3s)
    # Phase 4: EW Straight (E, W straight + right green; left red): "rrrrGGGrrrrrGGGr"
    # Phase 5: EW Straight Yellow:                                   "rrrryyyrrrrryyyr" (3s)
    # Phase 6: EW Left Turn (E, W left green; all others red):      "rrrrrrrGrrrrrrrG"
    # Phase 7: EW Left Yellow:                                       "rrrrrrryrrrrrrry" (3s)
    return """<tlLogics xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/tllogic_file.xsd">
    <tlLogic id="J0" type="static" programID="0" offset="0">
        <!-- Phase 0: North-South Straight Green (30s) -->
        <phase duration="30" state="GGGrrrrrGGGrrrrr"/>
        <!-- Phase 1: North-South Straight Yellow (3s) -->
        <phase duration="3"  state="yyyrrrrryyyrrrrr"/>
        <!-- Phase 2: North-South Left Turn Green (20s) -->
        <phase duration="20" state="rrrGrrrrrrrGrrrr"/>
        <!-- Phase 3: North-South Left Yellow (3s) -->
        <phase duration="3"  state="rrryrrrrrrryrrrr"/>
        <!-- Phase 4: East-West Straight Green (30s) -->
        <phase duration="30" state="rrrrGGGrrrrrGGGr"/>
        <!-- Phase 5: East-West Straight Yellow (3s) -->
        <phase duration="3"  state="rrrryyyrrrrryyyr"/>
        <!-- Phase 6: East-West Left Turn Green (20s) -->
        <phase duration="20" state="rrrrrrrGrrrrrrrG"/>
        <!-- Phase 7: East-West Left Yellow (3s) -->
        <phase duration="3"  state="rrrrrrryrrrrrrry"/>
    </tlLogic>
</tlLogics>
"""


def build_network():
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


if __name__ == "__main__":
    build_network()
