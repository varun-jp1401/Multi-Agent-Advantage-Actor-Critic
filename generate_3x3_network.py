"""
Generate 3x3 Grid Network for Visualization
Uses SAME MA2C model trained on 2x2 - tests generalization!

Run: python generate_3x3_network.py
"""

import sys
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

# Colors
class Colors:
    GREEN = '\033[92m'
    CYAN = '\033[96m'
    YELLOW = '\033[93m'
    END = '\033[0m'

print(f"\n{Colors.CYAN}{'='*70}{Colors.END}")
print(f"{Colors.CYAN}GENERATING 3×3 GRID NETWORK FOR VISUALIZATION{Colors.END}")
print(f"{Colors.CYAN}{'='*70}{Colors.END}\n")

# Create directory
network_dir = Path("data/networks/grid_3x3")
network_dir.mkdir(parents=True, exist_ok=True)

print(f"{Colors.GREEN}✓ Created: {network_dir}{Colors.END}")

# =============================================================================
# NODES (3x3 = 9 intersections)
# =============================================================================

print(f"\n{Colors.CYAN}Creating nodes file...{Colors.END}")

nodes_xml = """<?xml version="1.0" encoding="UTF-8"?>
<nodes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/nodes_file.xsd">
    <!-- 3x3 Grid: 9 intersections -->
    <node id="n_0_0" x="0.0" y="0.0" type="traffic_light"/>
    <node id="n_0_1" x="0.0" y="200.0" type="traffic_light"/>
    <node id="n_0_2" x="0.0" y="400.0" type="traffic_light"/>
    
    <node id="n_1_0" x="200.0" y="0.0" type="traffic_light"/>
    <node id="n_1_1" x="200.0" y="200.0" type="traffic_light"/>
    <node id="n_1_2" x="200.0" y="400.0" type="traffic_light"/>
    
    <node id="n_2_0" x="400.0" y="0.0" type="traffic_light"/>
    <node id="n_2_1" x="400.0" y="200.0" type="traffic_light"/>
    <node id="n_2_2" x="400.0" y="400.0" type="traffic_light"/>
    
    <!-- Boundary nodes for entering/exiting -->
    <node id="n_left_0" x="-100.0" y="0.0" type="priority"/>
    <node id="n_left_1" x="-100.0" y="200.0" type="priority"/>
    <node id="n_left_2" x="-100.0" y="400.0" type="priority"/>
    
    <node id="n_right_0" x="500.0" y="0.0" type="priority"/>
    <node id="n_right_1" x="500.0" y="200.0" type="priority"/>
    <node id="n_right_2" x="500.0" y="400.0" type="priority"/>
    
    <node id="n_bottom_0" x="0.0" y="-100.0" type="priority"/>
    <node id="n_bottom_1" x="200.0" y="-100.0" type="priority"/>
    <node id="n_bottom_2" x="400.0" y="-100.0" type="priority"/>
    
    <node id="n_top_0" x="0.0" y="500.0" type="priority"/>
    <node id="n_top_1" x="200.0" y="500.0" type="priority"/>
    <node id="n_top_2" x="400.0" y="500.0" type="priority"/>
</nodes>
"""

nodes_file = network_dir / "network.nod.xml"
nodes_file.write_text(nodes_xml, encoding='utf-8')
print(f"{Colors.GREEN}✓ Saved: network.nod.xml (9 intersections){Colors.END}")

# =============================================================================
# EDGES (connecting all nodes)
# =============================================================================

print(f"{Colors.CYAN}Creating edges file...{Colors.END}")

edges_xml = """<?xml version="1.0" encoding="UTF-8"?>
<edges xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/edges_file.xsd">
    <!-- Horizontal edges (left to right) -->
    <!-- Row 0 -->
    <edge id="left_to_0_0" from="n_left_0" to="n_0_0" numLanes="2" speed="13.89"/>
    <edge id="0_0_to_1_0" from="n_0_0" to="n_1_0" numLanes="2" speed="13.89"/>
    <edge id="1_0_to_2_0" from="n_1_0" to="n_2_0" numLanes="2" speed="13.89"/>
    <edge id="2_0_to_right" from="n_2_0" to="n_right_0" numLanes="2" speed="13.89"/>
    
    <!-- Row 1 -->
    <edge id="left_to_0_1" from="n_left_1" to="n_0_1" numLanes="2" speed="13.89"/>
    <edge id="0_1_to_1_1" from="n_0_1" to="n_1_1" numLanes="2" speed="13.89"/>
    <edge id="1_1_to_2_1" from="n_1_1" to="n_2_1" numLanes="2" speed="13.89"/>
    <edge id="2_1_to_right" from="n_2_1" to="n_right_1" numLanes="2" speed="13.89"/>
    
    <!-- Row 2 -->
    <edge id="left_to_0_2" from="n_left_2" to="n_0_2" numLanes="2" speed="13.89"/>
    <edge id="0_2_to_1_2" from="n_0_2" to="n_1_2" numLanes="2" speed="13.89"/>
    <edge id="1_2_to_2_2" from="n_1_2" to="n_2_2" numLanes="2" speed="13.89"/>
    <edge id="2_2_to_right" from="n_2_2" to="n_right_2" numLanes="2" speed="13.89"/>
    
    <!-- Horizontal edges (right to left) -->
    <!-- Row 0 -->
    <edge id="right_to_2_0" from="n_right_0" to="n_2_0" numLanes="2" speed="13.89"/>
    <edge id="2_0_to_1_0_rev" from="n_2_0" to="n_1_0" numLanes="2" speed="13.89"/>
    <edge id="1_0_to_0_0_rev" from="n_1_0" to="n_0_0" numLanes="2" speed="13.89"/>
    <edge id="0_0_to_left" from="n_0_0" to="n_left_0" numLanes="2" speed="13.89"/>
    
    <!-- Row 1 -->
    <edge id="right_to_2_1" from="n_right_1" to="n_2_1" numLanes="2" speed="13.89"/>
    <edge id="2_1_to_1_1_rev" from="n_2_1" to="n_1_1" numLanes="2" speed="13.89"/>
    <edge id="1_1_to_0_1_rev" from="n_1_1" to="n_0_1" numLanes="2" speed="13.89"/>
    <edge id="0_1_to_left" from="n_0_1" to="n_left_1" numLanes="2" speed="13.89"/>
    
    <!-- Row 2 -->
    <edge id="right_to_2_2" from="n_right_2" to="n_2_2" numLanes="2" speed="13.89"/>
    <edge id="2_2_to_1_2_rev" from="n_2_2" to="n_1_2" numLanes="2" speed="13.89"/>
    <edge id="1_2_to_0_2_rev" from="n_1_2" to="n_0_2" numLanes="2" speed="13.89"/>
    <edge id="0_2_to_left" from="n_0_2" to="n_left_2" numLanes="2" speed="13.89"/>
    
    <!-- Vertical edges (bottom to top) -->
    <!-- Column 0 -->
    <edge id="bottom_to_0_0" from="n_bottom_0" to="n_0_0" numLanes="2" speed="13.89"/>
    <edge id="0_0_to_0_1" from="n_0_0" to="n_0_1" numLanes="2" speed="13.89"/>
    <edge id="0_1_to_0_2" from="n_0_1" to="n_0_2" numLanes="2" speed="13.89"/>
    <edge id="0_2_to_top" from="n_0_2" to="n_top_0" numLanes="2" speed="13.89"/>
    
    <!-- Column 1 -->
    <edge id="bottom_to_1_0" from="n_bottom_1" to="n_1_0" numLanes="2" speed="13.89"/>
    <edge id="1_0_to_1_1" from="n_1_0" to="n_1_1" numLanes="2" speed="13.89"/>
    <edge id="1_1_to_1_2" from="n_1_1" to="n_1_2" numLanes="2" speed="13.89"/>
    <edge id="1_2_to_top" from="n_1_2" to="n_top_1" numLanes="2" speed="13.89"/>
    
    <!-- Column 2 -->
    <edge id="bottom_to_2_0" from="n_bottom_2" to="n_2_0" numLanes="2" speed="13.89"/>
    <edge id="2_0_to_2_1" from="n_2_0" to="n_2_1" numLanes="2" speed="13.89"/>
    <edge id="2_1_to_2_2" from="n_2_1" to="n_2_2" numLanes="2" speed="13.89"/>
    <edge id="2_2_to_top" from="n_2_2" to="n_top_2" numLanes="2" speed="13.89"/>
    
    <!-- Vertical edges (top to bottom) -->
    <!-- Column 0 -->
    <edge id="top_to_0_2" from="n_top_0" to="n_0_2" numLanes="2" speed="13.89"/>
    <edge id="0_2_to_0_1_rev" from="n_0_2" to="n_0_1" numLanes="2" speed="13.89"/>
    <edge id="0_1_to_0_0_rev" from="n_0_1" to="n_0_0" numLanes="2" speed="13.89"/>
    <edge id="0_0_to_bottom" from="n_0_0" to="n_bottom_0" numLanes="2" speed="13.89"/>
    
    <!-- Column 1 -->
    <edge id="top_to_1_2" from="n_top_1" to="n_1_2" numLanes="2" speed="13.89"/>
    <edge id="1_2_to_1_1_rev" from="n_1_2" to="n_1_1" numLanes="2" speed="13.89"/>
    <edge id="1_1_to_1_0_rev" from="n_1_1" to="n_1_0" numLanes="2" speed="13.89"/>
    <edge id="1_0_to_bottom" from="n_1_0" to="n_bottom_1" numLanes="2" speed="13.89"/>
    
    <!-- Column 2 -->
    <edge id="top_to_2_2" from="n_top_2" to="n_2_2" numLanes="2" speed="13.89"/>
    <edge id="2_2_to_2_1_rev" from="n_2_2" to="n_2_1" numLanes="2" speed="13.89"/>
    <edge id="2_1_to_2_0_rev" from="n_2_1" to="n_2_0" numLanes="2" speed="13.89"/>
    <edge id="2_0_to_bottom" from="n_2_0" to="n_bottom_2" numLanes="2" speed="13.89"/>
</edges>
"""

edges_file = network_dir / "network.edg.xml"
edges_file.write_text(edges_xml, encoding='utf-8')
print(f"{Colors.GREEN}✓ Saved: network.edg.xml{Colors.END}")

# =============================================================================
# GENERATE NETWORK WITH NETCONVERT
# =============================================================================

print(f"\n{Colors.CYAN}Running netconvert...{Colors.END}")

output_file = network_dir / "network.net.xml"

netconvert_cmd = [
    "netconvert",
    "--node-files", str(nodes_file),
    "--edge-files", str(edges_file),
    "--output-file", str(output_file),
    "--no-turnarounds", "false",
    "--junctions.corner-detail", "5",
    "--tls.default-type", "static"
]

result = subprocess.run(netconvert_cmd, capture_output=True, text=True)

if result.returncode == 0:
    print(f"{Colors.GREEN}✓ Network generated: network.net.xml{Colors.END}")
else:
    print(f"{Colors.RED}✗ Error generating network{Colors.END}")
    print(result.stderr)
    sys.exit(1)

# =============================================================================
# CREATE ROUTES
# =============================================================================

print(f"\n{Colors.CYAN}Creating routes file...{Colors.END}")

routes_xml = """<?xml version="1.0" encoding="UTF-8"?>
<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">
    <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5" maxSpeed="50"/>
    
    <!-- Horizontal flows (West to East) -->
    <flow id="flow_h_0" type="car" from="left_to_0_0" to="2_0_to_right" begin="0" end="3600" probability="0.08"/>
    <flow id="flow_h_1" type="car" from="left_to_0_1" to="2_1_to_right" begin="0" end="3600" probability="0.08"/>
    <flow id="flow_h_2" type="car" from="left_to_0_2" to="2_2_to_right" begin="0" end="3600" probability="0.08"/>
    
    <!-- Horizontal flows (East to West) -->
    <flow id="flow_h_rev_0" type="car" from="right_to_2_0" to="0_0_to_left" begin="0" end="3600" probability="0.08"/>
    <flow id="flow_h_rev_1" type="car" from="right_to_2_1" to="0_1_to_left" begin="0" end="3600" probability="0.08"/>
    <flow id="flow_h_rev_2" type="car" from="right_to_2_2" to="0_2_to_left" begin="0" end="3600" probability="0.08"/>
    
    <!-- Vertical flows (South to North) -->
    <flow id="flow_v_0" type="car" from="bottom_to_0_0" to="0_2_to_top" begin="0" end="3600" probability="0.08"/>
    <flow id="flow_v_1" type="car" from="bottom_to_1_0" to="1_2_to_top" begin="0" end="3600" probability="0.08"/>
    <flow id="flow_v_2" type="car" from="bottom_to_2_0" to="2_2_to_top" begin="0" end="3600" probability="0.08"/>
    
    <!-- Vertical flows (North to South) -->
    <flow id="flow_v_rev_0" type="car" from="top_to_0_2" to="0_0_to_bottom" begin="0" end="3600" probability="0.08"/>
    <flow id="flow_v_rev_1" type="car" from="top_to_1_2" to="1_0_to_bottom" begin="0" end="3600" probability="0.08"/>
    <flow id="flow_v_rev_2" type="car" from="top_to_2_2" to="2_0_to_bottom" begin="0" end="3600" probability="0.08"/>
</routes>
"""

routes_file = network_dir / "routes.rou.xml"
routes_file.write_text(routes_xml, encoding='utf-8')
print(f"{Colors.GREEN}✓ Saved: routes.rou.xml{Colors.END}")

# =============================================================================
# CREATE SUMO CONFIG
# =============================================================================

print(f"\n{Colors.CYAN}Creating SUMO configuration...{Colors.END}")

sumo_config_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<configuration xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/sumoConfiguration.xsd">
    <input>
        <net-file value="network.net.xml"/>
        <route-files value="routes.rou.xml"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="3600"/>
    </time>
</configuration>
"""

config_file = network_dir / "scenario.sumocfg"
config_file.write_text(sumo_config_xml, encoding='utf-8')
print(f"{Colors.GREEN}✓ Saved: scenario.sumocfg{Colors.END}")

# =============================================================================
# SUMMARY
# =============================================================================

print(f"\n{Colors.GREEN}{'='*70}{Colors.END}")
print(f"{Colors.GREEN}✅ 3×3 GRID NETWORK CREATED!{Colors.END}")
print(f"{Colors.GREEN}{'='*70}{Colors.END}")

print(f"\n📊 Network Stats:")
print(f"   Intersections: 9 (3×3 grid)")
print(f"   Controlled lanes: ~36")
print(f"   Network size: 400m × 400m")

print(f"\n📁 Files Created:")
print(f"   {network_dir}/")
print(f"   ├── network.nod.xml")
print(f"   ├── network.edg.xml")
print(f"   ├── network.net.xml")
print(f"   ├── routes.rou.xml")
print(f"   └── scenario.sumocfg")

print(f"\n{Colors.YELLOW}💡 This uses the SAME traffic light phases as 2×2:{Colors.END}")
print(f"   Your trained model will work on this network!")
print(f"   (Thanks to lane-level agents and shared weights)")

print(f"\n🎯 Next: Run visualization with your trained model!")
print(f"   python visualize_ma2c_3x3.py")

print()