"""Script to build SUMO networks and traffic light programs for 4-way mixed traffic intersections.

Supports two topologies via `--topology {3x3, 5x3, all}`:
  1. `3x3` (Base Chapter 3 intersection):
     - Symmetric 3 lanes per approach (0: R [RTOR 's'], 1: S, 2: L) -> 12 incoming/outgoing lanes
     - 12 signal links (0..11 clockwise N -> E -> S -> W), RTOR 's' on [0, 3, 6, 9]
     - Outputs to `net/3x3/intersection_3x3.{nod,edg,con,tll,net}.xml` and `net/3x3/intersection_3x3.sumocfg`
  2. `5x3` (Transfer Chapter 4 arterial-collector intersection):
     - North-South (N2J0, S2J0, J02N, J02S): 5 lanes (0: R, 1..3: S, 4: L)
     - East-West   (E2J0, W2J0, J02E, J02W): 3 lanes (0: R, 1: S, 2: L)
     - 16 signal links (0..15 clockwise N -> E -> S -> W), RTOR 's' on [0, 5, 8, 13]
     - Outputs to `net/intersection.net.xml` (canonical) and `net/5x3/intersection_5x3.{net.xml,sumocfg}`

Both topologies define two 4-action signal programs: `split_4phase` and `symmetric_4phase`.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from typing import Any


TOPOLOGY_SPECS: dict[str, dict[str, Any]] = {
    "3x3": {
        "expected_incoming": {"N2J0": 3, "S2J0": 3, "E2J0": 3, "W2J0": 3},
        "expected_outgoing": {"J02N": 3, "J02S": 3, "J02E": 3, "J02W": 3},
        "n_links": 12,
        "right_turn_indices": [0, 3, 6, 9],
    },
    "5x3": {
        "expected_incoming": {"N2J0": 5, "S2J0": 5, "E2J0": 3, "W2J0": 3},
        "expected_outgoing": {"J02N": 5, "J02S": 5, "J02E": 3, "J02W": 3},
        "n_links": 16,
        "right_turn_indices": [0, 5, 8, 13],
    },
}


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


def generate_edges(topology: str = "5x3") -> str:
    """Generate edge definitions for the requested topology ('3x3' or '5x3')."""
    if topology == "3x3":
        return """<edges xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/edges_file.xsd">
    <!-- Symmetric 3-lane Inflow edges (length 400m, speed 16.67 m/s, width 3.2m) -->
    <edge id="N2J0" from="N" to="J0" numLanes="3" speed="16.67" width="3.2"/>
    <edge id="S2J0" from="S" to="J0" numLanes="3" speed="16.67" width="3.2"/>
    <edge id="E2J0" from="E" to="J0" numLanes="3" speed="16.67" width="3.2"/>
    <edge id="W2J0" from="W" to="J0" numLanes="3" speed="16.67" width="3.2"/>

    <!-- Symmetric 3-lane Outflow edges (length 400m, speed 16.67 m/s, width 3.2m) -->
    <edge id="J02N" from="J0" to="N" numLanes="3" speed="16.67" width="3.2"/>
    <edge id="J02S" from="J0" to="S" numLanes="3" speed="16.67" width="3.2"/>
    <edge id="J02E" from="J0" to="E" numLanes="3" speed="16.67" width="3.2"/>
    <edge id="J02W" from="J0" to="W" numLanes="3" speed="16.67" width="3.2"/>
</edges>
"""
    if topology == "5x3":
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
    raise ValueError(f"Unsupported topology: {topology!r}")


def generate_connections(topology: str = "5x3") -> str:
    """Generate connections for 3x3 (12 links) or 5x3 (16 links) clockwise N -> E -> S -> W."""
    if topology == "3x3":
        return """<connections xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/connections_file.xsd">
    <!-- North (N2J0: 3 lanes -> dedicated R, S, L) -->
    <connection from="N2J0" to="J02W" fromLane="0" toLane="0"/> <!-- Link 0: Right to West lane 0 -->
    <connection from="N2J0" to="J02S" fromLane="1" toLane="1"/> <!-- Link 1: Straight to South lane 1 -->
    <connection from="N2J0" to="J02E" fromLane="2" toLane="2"/> <!-- Link 2: Left to East lane 2 -->

    <!-- East (E2J0: 3 lanes -> dedicated R, S, L) -->
    <connection from="E2J0" to="J02N" fromLane="0" toLane="0"/> <!-- Link 3: Right to North lane 0 -->
    <connection from="E2J0" to="J02W" fromLane="1" toLane="1"/> <!-- Link 4: Straight to West lane 1 -->
    <connection from="E2J0" to="J02S" fromLane="2" toLane="2"/> <!-- Link 5: Left to South lane 2 -->

    <!-- South (S2J0: 3 lanes -> dedicated R, S, L) -->
    <connection from="S2J0" to="J02E" fromLane="0" toLane="0"/> <!-- Link 6: Right to East lane 0 -->
    <connection from="S2J0" to="J02N" fromLane="1" toLane="1"/> <!-- Link 7: Straight to North lane 1 -->
    <connection from="S2J0" to="J02W" fromLane="2" toLane="2"/> <!-- Link 8: Left to West lane 2 -->

    <!-- West (W2J0: 3 lanes -> dedicated R, S, L) -->
    <connection from="W2J0" to="J02S" fromLane="0" toLane="0"/> <!-- Link 9: Right to South lane 0 -->
    <connection from="W2J0" to="J02E" fromLane="1" toLane="1"/> <!-- Link 10: Straight to East lane 1 -->
    <connection from="W2J0" to="J02N" fromLane="2" toLane="2"/> <!-- Link 11: Left to North lane 2 -->
</connections>
"""
    if topology == "5x3":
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
    raise ValueError(f"Unsupported topology: {topology!r}")


def generate_tllogic(topology: str = "5x3") -> str:
    """Generate both 8-phase traffic light programs (split_4phase and symmetric_4phase) with RTOR 's'."""
    if topology == "3x3":
        return """<tlLogics xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/tllogic_file.xsd">
    <tlLogic id="J0" type="static" programID="split_4phase" offset="0">
        <!-- Action 0: NORTH_ALL Green (G at 0..2, s at 3,6,9) -->
        <phase duration="25" state="GGGsrrsrrsrr"/>
        <!-- Action 0: NORTH_ALL Yellow (3s) -->
        <phase duration="3"  state="yyysrrsrrsrr"/>
        <!-- Action 1: EAST_ALL Green (G at 3..5, s at 0,6,9) -->
        <phase duration="25" state="srrGGGsrrsrr"/>
        <!-- Action 1: EAST_ALL Yellow (3s) -->
        <phase duration="3"  state="srryyysrrsrr"/>
        <!-- Action 2: SOUTH_ALL Green (G at 6..8, s at 0,3,9) -->
        <phase duration="25" state="srrsrrGGGsrr"/>
        <!-- Action 2: SOUTH_ALL Yellow (3s) -->
        <phase duration="3"  state="srrsrryyysrr"/>
        <!-- Action 3: WEST_ALL Green (G at 9..11, s at 0,3,6) -->
        <phase duration="25" state="srrsrrsrrGGG"/>
        <!-- Action 3: WEST_ALL Yellow (3s) -->
        <phase duration="3"  state="srrsrrsrryyy"/>
    </tlLogic>
    <tlLogic id="J0" type="static" programID="symmetric_4phase" offset="0">
        <!-- Action 0: NS_STRAIGHT Green (G at 0,1,6,7, s at 3,9) -->
        <phase duration="35" state="GGrsrrGGrsrr"/>
        <!-- Action 0: NS_STRAIGHT Yellow (3s) -->
        <phase duration="3"  state="yyrsrryyrsrr"/>
        <!-- Action 1: NS_LEFT Green (G at 2,8, s at 0,3,6,9) -->
        <phase duration="15" state="srGsrrsrGsrr"/>
        <!-- Action 1: NS_LEFT Yellow (3s) -->
        <phase duration="3"  state="srysrrsrysrr"/>
        <!-- Action 2: EW_STRAIGHT Green (G at 3,4,9,10, s at 0,6) -->
        <phase duration="35" state="srrGGrsrrGGr"/>
        <!-- Action 2: EW_STRAIGHT Yellow (3s) -->
        <phase duration="3"  state="srryyrsrryyr"/>
        <!-- Action 3: EW_LEFT Green (G at 5,11, s at 0,3,6,9) -->
        <phase duration="15" state="srrsrGsrrsrG"/>
        <!-- Action 3: EW_LEFT Yellow (3s) -->
        <phase duration="3"  state="srrsrysrrsry"/>
    </tlLogic>
</tlLogics>
"""
    if topology == "5x3":
        return """<tlLogics xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/tllogic_file.xsd">
    <tlLogic id="J0" type="static" programID="split_4phase" offset="0">
        <!-- Action 0: NORTH_ALL Green (G at 0..4, s at 5,8,13) -->
        <phase duration="30" state="GGGGGsrrsrrrrsrr"/>
        <!-- Action 0: NORTH_ALL Yellow (3s) -->
        <phase duration="3"  state="yyyyysrrsrrrrsrr"/>
        <!-- Action 1: EAST_ALL Green (G at 5..7, s at 0,8,13) -->
        <phase duration="40" state="srrrrGGGsrrrrsrr"/>
        <!-- Action 1: EAST_ALL Yellow (3s) -->
        <phase duration="3"  state="srrrryyysrrrrsrr"/>
        <!-- Action 2: SOUTH_ALL Green (G at 8..12, s at 0,5,13) -->
        <phase duration="30" state="srrrrsrrGGGGGsrr"/>
        <!-- Action 2: SOUTH_ALL Yellow (3s) -->
        <phase duration="3"  state="srrrrsrryyyyysrr"/>
        <!-- Action 3: WEST_ALL Green (G at 13..15, s at 0,5,8) -->
        <phase duration="40" state="srrrrsrrsrrrrGGG"/>
        <!-- Action 3: WEST_ALL Yellow (3s) -->
        <phase duration="3"  state="srrrrsrrsrrrryyy"/>
    </tlLogic>
    <tlLogic id="J0" type="static" programID="symmetric_4phase" offset="0">
        <!-- Action 0: NS_STRAIGHT Green (G at 0..3,8..11, s at 5,13) -->
        <phase duration="25" state="GGGGrsrrGGGGrsrr"/>
        <!-- Action 0: NS_STRAIGHT Yellow (3s) -->
        <phase duration="3"  state="yyyyrsrryyyyrsrr"/>
        <!-- Action 1: NS_LEFT Green (G at 4,12, s at 0,5,8,13) -->
        <phase duration="20" state="srrrGsrrsrrrGsrr"/>
        <!-- Action 1: NS_LEFT Yellow (3s) -->
        <phase duration="3"  state="srrrysrrsrrrysrr"/>
        <!-- Action 2: EW_STRAIGHT Green (G at 5,6,13,14, s at 0,8) -->
        <phase duration="15" state="srrrrGGrsrrrrGGr"/>
        <!-- Action 2: EW_STRAIGHT Yellow (3s) -->
        <phase duration="3"  state="srrrryyrsrrrryyr"/>
        <!-- Action 3: EW_LEFT Green (G at 7,15, s at 0,5,8,13) -->
        <phase duration="50" state="srrrrsrGsrrrrsrG"/>
        <!-- Action 3: EW_LEFT Yellow (3s) -->
        <phase duration="3"  state="srrrrsrysrrrrsry"/>
    </tlLogic>
</tlLogics>
"""
    raise ValueError(f"Unsupported topology: {topology!r}")


def generate_sumocfg(net_rel: str, route_rel: str, add_rel: str, gui_rel: str) -> str:
    """Generate a .sumocfg file with Sublane SL2015 and safety settings."""
    return f"""<configuration xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/sumoConfiguration.xsd">
    <input>
        <net-file value="{net_rel}"/>
        <route-files value="{route_rel}"/>
        <additional-files value="{add_rel}"/>
    </input>

    <time>
        <begin value="0"/>
        <end value="3600"/>
        <step-length value="1.0"/>
    </time>

    <processing>
        <!-- Sublane model activation -->
        <lateral-resolution value="0.8"/>
        <!-- Safety and telemetry parameters -->
        <collision.action value="warn"/>
        <collision.check-junctions value="true"/>
        <time-to-teleport value="-1"/>
        <waiting-time-memory value="1000"/>
    </processing>

    <report>
        <verbose value="false"/>
        <no-step-log value="true"/>
        <no-warnings value="true"/>
    </report>

    <gui_only>
        <gui-settings-file value="{gui_rel}"/>
        <start value="true"/>
    </gui_only>
</configuration>
"""


def inspect_net_connections(net_file: str, topology: str = "5x3") -> None:
    """Parse generated .net.xml and verify traffic light connections, RTOR indices, and both programs."""
    spec = TOPOLOGY_SPECS[topology]
    expected_n_links = int(spec["n_links"])
    expected_rtor = list(spec["right_turn_indices"])

    tree = ET.parse(net_file)
    root = tree.getroot()

    edge_lanes = {
        edge.get("id", ""): len(edge.findall("lane"))
        for edge in root.findall("edge")
        if not edge.get("id", "").startswith(":")
    }
    for eid, n_lanes in spec["expected_incoming"].items():
        assert edge_lanes.get(eid) == n_lanes, f"[{topology}] {eid} expected {n_lanes} lanes, got {edge_lanes.get(eid)}"
    for eid, n_lanes in spec["expected_outgoing"].items():
        assert edge_lanes.get(eid) == n_lanes, f"[{topology}] {eid} expected {n_lanes} lanes, got {edge_lanes.get(eid)}"

    print("\n" + "=" * 80)
    print(f"VERIFICATION: TRAFFIC LIGHT LINK INDICES AT J0 ({topology}: {os.path.basename(net_file)})")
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
    print(f"Total verified signal links at J0 ({topology}): {len(tls_conns)}")
    assert len(tls_conns) == expected_n_links, (
        f"[{topology}] Expected {expected_n_links} signal links, got {len(tls_conns)}!"
    )

    right_turn_indices = [c[0] for c in tls_conns if c[5] == "r"]
    print(f"Right-turn (dir='r') link indices: {right_turn_indices}")
    assert right_turn_indices == expected_rtor, (
        f"[{topology}] Expected right-turn links at {expected_rtor}, got {right_turn_indices}!"
    )

    programs_found: set[str] = set()
    for tl in root.findall("tlLogic"):
        if tl.get("id") == "J0":
            prog_id = tl.get("programID", "")
            programs_found.add(prog_id)
            phases = tl.findall("phase")
            print(f"  Program '{prog_id}' ({len(phases)} phases):")
            assert len(phases) == 8, f"Expected 8 phases for '{prog_id}', got {len(phases)}!"
            for i, p in enumerate(phases):
                state = p.get("state", "")
                dur = p.get("duration", "")
                print(f"    Phase {i} (duration {dur:>2}s): state = '{state}' (len={len(state)})")
                assert len(state) == expected_n_links, (
                    f"[{topology}] Phase {i} state '{state}' length is {len(state)}, expected {expected_n_links}!"
                )

    expected_programs = {"split_4phase", "symmetric_4phase"}
    assert expected_programs.issubset(programs_found), (
        f"Missing expected programs {expected_programs}; found {programs_found}"
    )
    print("=" * 80 + "\n")


def _compile_netconvert(
    nod_file: str,
    edg_file: str,
    con_file: str,
    tll_file: str,
    net_file: str,
) -> None:
    """Invoke SUMO netconvert to compile XML network inputs into .net.xml."""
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
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        print("netconvert failed:", result.stderr, file=sys.stderr)
        sys.exit(1)
    print("netconvert succeeded! Generated:", net_file)


def build_network(topology: str = "5x3") -> str:
    """Build XML network components and compile with netconvert for '3x3' or '5x3'."""
    if topology not in TOPOLOGY_SPECS:
        raise ValueError(f"Unknown topology {topology!r}. Expected '3x3' or '5x3'.")

    net_dir = os.path.dirname(os.path.abspath(__file__))
    if topology == "3x3":
        topo_dir = os.path.join(net_dir, "3x3")
        os.makedirs(topo_dir, exist_ok=True)
        prefix = os.path.join(topo_dir, "intersection_3x3")
        nod_file = f"{prefix}.nod.xml"
        edg_file = f"{prefix}.edg.xml"
        con_file = f"{prefix}.con.xml"
        tll_file = f"{prefix}.tll.xml"
        net_file = f"{prefix}.net.xml"
        cfg_file = f"{prefix}.sumocfg"
        cfg_content = generate_sumocfg(
            net_rel="intersection_3x3.net.xml",
            route_rel="../../scenarios/3x3/scenario_normal.rou.xml",
            add_rel="../mixed_vehicles.add.xml",
            gui_rel="../gui-settings.xml",
        )
    else:
        nod_file = os.path.join(net_dir, "intersection.nod.xml")
        edg_file = os.path.join(net_dir, "intersection.edg.xml")
        con_file = os.path.join(net_dir, "intersection.con.xml")
        tll_file = os.path.join(net_dir, "intersection.tll.xml")
        net_file = os.path.join(net_dir, "intersection.net.xml")
        cfg_file = ""
        cfg_content = ""

    with open(nod_file, "w", encoding="utf-8") as f:
        f.write(generate_nodes())
    with open(edg_file, "w", encoding="utf-8") as f:
        f.write(generate_edges(topology))
    with open(con_file, "w", encoding="utf-8") as f:
        f.write(generate_connections(topology))
    with open(tll_file, "w", encoding="utf-8") as f:
        f.write(generate_tllogic(topology))

    _compile_netconvert(nod_file, edg_file, con_file, tll_file, net_file)
    inspect_net_connections(net_file, topology=topology)

    if topology == "3x3":
        with open(cfg_file, "w", encoding="utf-8") as f:
            f.write(cfg_content)
        print("Generated 3x3 sumocfg:", cfg_file)
    else:
        # Also populate net/5x3/ canonical mirror for structured topology lookups
        dir_5x3 = os.path.join(net_dir, "5x3")
        os.makedirs(dir_5x3, exist_ok=True)
        shutil.copy2(net_file, os.path.join(dir_5x3, "intersection_5x3.net.xml"))
        with open(os.path.join(dir_5x3, "intersection_5x3.sumocfg"), "w", encoding="utf-8") as f:
            f.write(
                generate_sumocfg(
                    net_rel="intersection_5x3.net.xml",
                    route_rel="../../scenarios/scenario_normal.rou.xml",
                    add_rel="../mixed_vehicles.add.xml",
                    gui_rel="../gui-settings.xml",
                )
            )
    return net_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SUMO intersection networks (3x3 and/or 5x3).")
    parser.add_argument(
        "--topology",
        choices=["3x3", "5x3", "all"],
        default="all",
        help="Topology to build: 3x3, 5x3, or all (default: all).",
    )
    args = parser.parse_args()
    targets = ["3x3", "5x3"] if args.topology == "all" else [args.topology]
    for topo in targets:
        build_network(topo)


if __name__ == "__main__":
    main()
