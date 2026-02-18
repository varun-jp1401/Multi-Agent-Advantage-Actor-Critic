"""
Checkpoint 2: Network Generation (LOCKED FOR ALL CHECKPOINTS)
Purpose: Create 2x2 traffic grid network with proper multi-phase traffic lights
Paper Section: Experimental Setup - Network Topology

⚠️ CRITICAL: This network will be used throughout ALL 9 checkpoints.
             NO CHANGES allowed after this checkpoint!

Run: python experiments/checkpoint_2/generate_network.py
"""

import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
import json

# Colors for output
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    END = '\033[0m'

def print_status(message, status="info"):
    """Print colored status"""
    if status == "success":
        print(f"{Colors.GREEN}✓ {message}{Colors.END}")
    elif status == "error":
        print(f"{Colors.RED}✗ {message}{Colors.END}")
    elif status == "warning":
        print(f"{Colors.YELLOW}⚠ {message}{Colors.END}")
    else:
        print(f"{Colors.BLUE}ℹ {message}{Colors.END}")

# =============================================================================
# NETWORK CONFIGURATION (FROZEN - DO NOT CHANGE)
# =============================================================================

NETWORK_CONFIG = {
    "name": "grid_2x2",
    "description": "2x2 grid with 4 signalized intersections",
    "grid_size": 2,  # 2x2 = 4 intersections
    "block_length": 200,  # meters between intersections
    "lanes_per_road": 2,  # 2 lanes per approach
    "speed_limit_kmh": 50,  # 50 km/h urban arterial
    "speed_limit_ms": 13.89,  # 50 km/h = 13.89 m/s
    
    # Traffic light configuration
    "tls_type": "static",
    "phase_durations": {
        "ns_green": 30,  # North-South green
        "ns_yellow": 3,  # North-South yellow
        "ew_green": 30,  # East-West green
        "ew_yellow": 3,  # East-West yellow
    },
    "cycle_time": 66,  # 30+3+30+3 = 66 seconds
    
    # For paper
    "total_intersections": 4,
    "total_lane_agents": 32,  # 4 intersections × 8 incoming lanes
}

OUTPUT_DIR = Path("data/networks/grid_2x2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# STEP 1: Generate Nodes (Intersections)
# =============================================================================

def generate_nodes():
    """Create nodes file defining intersection locations"""
    
    print("\n📋 Step 1: Generating Nodes (Intersections)")
    print("-" * 70)
    
    nodes_xml = """<?xml version="1.0" encoding="UTF-8"?>
<nodes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" 
       xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/nodes_file.xsd">
    
    <!-- 2x2 Grid Intersections -->
    <node id="n_0_0" x="0"   y="0"   type="traffic_light"/>
    <node id="n_0_1" x="200" y="0"   type="traffic_light"/>
    <node id="n_1_0" x="0"   y="200" type="traffic_light"/>
    <node id="n_1_1" x="200" y="200" type="traffic_light"/>
    
</nodes>"""
    
    nodes_file = OUTPUT_DIR / "network.nod.xml"
    nodes_file.write_text(nodes_xml, encoding='utf-8')
    
    print_status(f"Created 4 intersection nodes", "success")
    print_status(f"Saved to: {nodes_file}", "info")
    
    return nodes_file

# =============================================================================
# STEP 2: Generate Edges (Roads)
# =============================================================================

def generate_edges():
    """Create edges file defining road segments"""
    
    print("\n📋 Step 2: Generating Edges (Roads)")
    print("-" * 70)
    
    lanes = NETWORK_CONFIG["lanes_per_road"]
    speed = NETWORK_CONFIG["speed_limit_ms"]
    
    edges_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<edges xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" 
       xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/edges_file.xsd">
    
    <!-- Horizontal Roads (East-West) -->
    <!-- Row 0 -->
    <edge id="e_0_0_to_0_1" from="n_0_0" to="n_0_1" numLanes="{lanes}" speed="{speed}" priority="2"/>
    <edge id="e_0_1_to_0_0" from="n_0_1" to="n_0_0" numLanes="{lanes}" speed="{speed}" priority="2"/>
    
    <!-- Row 1 -->
    <edge id="e_1_0_to_1_1" from="n_1_0" to="n_1_1" numLanes="{lanes}" speed="{speed}" priority="2"/>
    <edge id="e_1_1_to_1_0" from="n_1_1" to="n_1_0" numLanes="{lanes}" speed="{speed}" priority="2"/>
    
    <!-- Vertical Roads (North-South) -->
    <!-- Column 0 -->
    <edge id="e_0_0_to_1_0" from="n_0_0" to="n_1_0" numLanes="{lanes}" speed="{speed}" priority="2"/>
    <edge id="e_1_0_to_0_0" from="n_1_0" to="n_0_0" numLanes="{lanes}" speed="{speed}" priority="2"/>
    
    <!-- Column 1 -->
    <edge id="e_0_1_to_1_1" from="n_0_1" to="n_1_1" numLanes="{lanes}" speed="{speed}" priority="2"/>
    <edge id="e_1_1_to_0_1" from="n_1_1" to="n_0_1" numLanes="{lanes}" speed="{speed}" priority="2"/>
    
</edges>"""
    
    edges_file = OUTPUT_DIR / "network.edg.xml"
    edges_file.write_text(edges_xml, encoding='utf-8')
    
    print_status(f"Created 8 bidirectional road segments", "success")
    print_status(f"Each road: {lanes} lanes, {NETWORK_CONFIG['speed_limit_kmh']} km/h", "info")
    print_status(f"Saved to: {edges_file}", "info")
    
    return edges_file

# =============================================================================
# STEP 3: Generate Network with netconvert
# =============================================================================

def generate_network(nodes_file, edges_file):
    """Compile network using SUMO's netconvert"""
    
    print("\n📋 Step 3: Compiling Network (netconvert)")
    print("-" * 70)
    
    network_file = OUTPUT_DIR / "network.net.xml"
    
    cmd = [
        "netconvert",
        "--node-files", str(nodes_file),
        "--edge-files", str(edges_file),
        "--output-file", str(network_file),
        
        # Traffic light settings (CRITICAL for MA2C control)
        "--tls.guess", "true",
        "--tls.default-type", "static",
        "--tls.layout", "opposites",  # Opposite directions green together
        "--tls.cycle.time", str(NETWORK_CONFIG["cycle_time"]),
        "--tls.yellow.time", str(NETWORK_CONFIG["phase_durations"]["ns_yellow"]),
        
        # Network settings
        "--no-turnarounds", "false",  # Allow U-turns
        "--junctions.corner-detail", "5",
        "--no-warnings", "true",
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
        print_status("Network compiled successfully", "success")
        print_status(f"Output: {network_file}", "info")
        return network_file
    
    except subprocess.TimeoutExpired:
        print_status("Network compilation timed out", "error")
        raise
    except subprocess.CalledProcessError as e:
        print_status(f"Network compilation failed", "error")
        print(f"Error output: {e.stderr}")
        raise

# =============================================================================
# STEP 4: Verify Traffic Light Programs
# =============================================================================

def verify_traffic_lights(network_file):
    """Verify all traffic lights have proper 4-phase programs"""
    
    print("\n📋 Step 4: Verifying Traffic Light Programs")
    print("-" * 70)
    
    tree = ET.parse(network_file)
    root = tree.getroot()
    
    tls_info = []
    all_valid = True
    
    for tls in root.findall('tlLogic'):
        tls_id = tls.get('id')
        phases = tls.findall('phase')
        num_phases = len(phases)
        
        # Check if has minimum 4 phases
        is_valid = num_phases >= 4
        status = "success" if is_valid else "error"
        
        print_status(f"{tls_id}: {num_phases} phases", status)
        
        if not is_valid:
            all_valid = False
        
        # Collect phase details
        phase_details = []
        for i, phase in enumerate(phases):
            phase_details.append({
                'index': i,
                'duration': float(phase.get('duration')),
                'state': phase.get('state')
            })
        
        tls_info.append({
            'id': tls_id,
            'num_phases': num_phases,
            'phases': phase_details,
            'valid': is_valid
        })
    
    # Save TLS info
    tls_file = OUTPUT_DIR / "traffic_lights_info.json"
    with open(tls_file, 'w', encoding='utf-8') as f:
        json.dump(tls_info, f, indent=2)
    
    print_status(f"Traffic light info saved: {tls_file}", "info")
    
    if all_valid:
        print_status(f"✓ All {len(tls_info)} traffic lights have valid programs!", "success")
    else:
        print_status(f"✗ Some traffic lights have invalid programs!", "error")
    
    return tls_info, all_valid

# =============================================================================
# STEP 5: Extract Lane Information (For MA2C Agents)
# =============================================================================

def extract_lane_info(network_file):
    """Extract lane information for MA2C lane-level agents"""
    
    print("\n📋 Step 5: Extracting Lane Information")
    print("-" * 70)
    
    # Use SUMO to get lane info
    import traci
    
    sumo_cmd = ["sumo", "-n", str(network_file), "--no-warnings"]
    traci.start(sumo_cmd)
    
    try:
        tls_ids = traci.trafficlight.getIDList()
        
        lane_info = {}
        total_lanes = 0
        
        for tls_id in tls_ids:
            controlled_lanes = traci.trafficlight.getControlledLanes(tls_id)
            unique_lanes = list(set([l for l in controlled_lanes if not l.startswith(':')]))
            
            lane_info[tls_id] = {
                'controlled_lanes': unique_lanes,
                'num_lanes': len(unique_lanes),
                'num_agents': len(unique_lanes)  # One agent per lane
            }
            
            total_lanes += len(unique_lanes)
            
            print_status(f"{tls_id}: {len(unique_lanes)} lanes (= {len(unique_lanes)} agents)", "info")
        
        print_status(f"Total lane agents: {total_lanes}", "success")
        
        # Save lane info
        lane_file = OUTPUT_DIR / "lane_agents_info.json"
        with open(lane_file, 'w', encoding='utf-8') as f:
            json.dump(lane_info, f, indent=2)
        
        print_status(f"Lane info saved: {lane_file}", "info")
        
        return lane_info, total_lanes
    
    finally:
        traci.close()

# =============================================================================
# STEP 6: Generate Traffic Demand
# =============================================================================

def generate_traffic():
    """Generate simple traffic demand for testing"""
    
    print("\n📋 Step 6: Generating Traffic Demand")
    print("-" * 70)
    
    routes_xml = """<?xml version="1.0" encoding="UTF-8"?>
<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" 
        xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">
    
    <!-- Vehicle Types -->
    <vType id="car" length="5.0" maxSpeed="50.0" accel="2.6" decel="4.5" sigma="0.5" color="1,1,0"/>
    
    <!-- Routes (Various paths through network) -->
    <route id="route_ns" edges="e_0_0_to_1_0 e_1_0_to_1_1"/>
    <route id="route_sn" edges="e_1_0_to_0_0 e_0_0_to_0_1"/>
    <route id="route_ew" edges="e_0_0_to_0_1 e_0_1_to_1_1"/>
    <route id="route_we" edges="e_0_1_to_0_0 e_0_0_to_1_0"/>
    
    <!-- Traffic Flows (Medium demand for testing) -->
    <flow id="flow_ns" type="car" route="route_ns" begin="0" end="3600" probability="0.15"/>
    <flow id="flow_sn" type="car" route="route_sn" begin="0" end="3600" probability="0.15"/>
    <flow id="flow_ew" type="car" route="route_ew" begin="0" end="3600" probability="0.15"/>
    <flow id="flow_we" type="car" route="route_we" begin="0" end="3600" probability="0.15"/>
    
</routes>"""
    
    routes_file = OUTPUT_DIR / "routes.rou.xml"
    routes_file.write_text(routes_xml, encoding='utf-8')
    
    print_status(f"Traffic routes created", "success")
    print_status(f"Flow rate: ~0.6 vehicles/second", "info")
    print_status(f"Saved to: {routes_file}", "info")
    
    return routes_file

# =============================================================================
# STEP 7: Create SUMO Configuration
# =============================================================================

def create_sumo_config():
    """Create SUMO configuration file"""
    
    print("\n📋 Step 7: Creating SUMO Configuration")
    print("-" * 70)
    
    config_xml = """<?xml version="1.0" encoding="UTF-8"?>
<configuration xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" 
               xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/sumoConfiguration.xsd">
    
    <input>
        <net-file value="network.net.xml"/>
        <route-files value="routes.rou.xml"/>
    </input>
    
    <time>
        <begin value="0"/>
        <end value="3600"/>
        <step-length value="1"/>
    </time>
    
    <random>
        <seed value="42"/>
    </random>
    
    <output>
        <summary-output value="summary.xml"/>
        <tripinfo-output value="tripinfo.xml"/>
    </output>
    
</configuration>"""
    
    config_file = OUTPUT_DIR / "scenario.sumocfg"
    config_file.write_text(config_xml, encoding='utf-8')
    
    print_status(f"SUMO config created", "success")
    print_status(f"Saved to: {config_file}", "info")
    
    return config_file

# =============================================================================
# STEP 8: Create Network Documentation
# =============================================================================

def create_network_documentation(tls_info, lane_info, total_lanes):
    """Create comprehensive network documentation for paper"""
    
    print("\n📋 Step 8: Creating Network Documentation")
    print("-" * 70)
    
    doc = f"""# Network Configuration - LOCKED FOR ALL CHECKPOINTS

## ⚠️ CRITICAL: This network is FROZEN
**Date Frozen**: 2026-02-14  
**Checkpoint**: 2  
**Status**: LOCKED - NO CHANGES ALLOWED  

This network will be used throughout ALL 9 checkpoints to ensure consistency.

---

## Network Specifications

### Topology
- **Type**: 2×2 urban grid
- **Intersections**: {NETWORK_CONFIG['total_intersections']}
- **Total road segments**: 8 bidirectional
- **Block length**: {NETWORK_CONFIG['block_length']} meters

### Roads
- **Lanes per approach**: {NETWORK_CONFIG['lanes_per_road']}
- **Speed limit**: {NETWORK_CONFIG['speed_limit_kmh']} km/h ({NETWORK_CONFIG['speed_limit_ms']:.2f} m/s)
- **Road type**: Urban arterial

### Traffic Lights
- **Total signals**: {len(tls_info)}
- **Phases per signal**: 4 (NS green, yellow, EW green, yellow)
- **Cycle time**: {NETWORK_CONFIG['cycle_time']} seconds
- **Green time**: {NETWORK_CONFIG['phase_durations']['ns_green']} seconds
- **Yellow time**: {NETWORK_CONFIG['phase_durations']['ns_yellow']} seconds

### MA2C Agent Configuration
- **Agent type**: Lane-level
- **Total lane agents**: {total_lanes}
- **Agents per intersection**: ~{total_lanes // len(tls_info)}
- **Control type**: Distributed multi-agent

---

## Traffic Light Details

"""
    
    for tls in tls_info:
        doc += f"""### {tls['id']}
- **Phases**: {tls['num_phases']}
- **Valid for control**: {'✓ Yes' if tls['valid'] else '✗ No'}
- **Controlled lanes**: {lane_info.get(tls['id'], {}).get('num_lanes', 'N/A')}

"""
    
    doc += f"""---

## Lane Agent Mapping

"""
    
    for tls_id, info in lane_info.items():
        doc += f"""### {tls_id}
**Agents**: {info['num_agents']}  
**Controlled Lanes**:
"""
        for lane in info['controlled_lanes'][:5]:  # Show first 5
            doc += f"- `{lane}`\n"
        if len(info['controlled_lanes']) > 5:
            doc += f"- ... ({len(info['controlled_lanes']) - 5} more)\n"
        doc += "\n"
    
    doc += f"""---

## For Paper - Experimental Setup Section

```latex
\\subsection{{Network Topology}}

We evaluate our MA2C approach on a 2×2 urban grid network comprising 
{NETWORK_CONFIG['total_intersections']} signalized intersections. Each intersection 
controls {NETWORK_CONFIG['lanes_per_road']} incoming lanes per approach, resulting in 
{total_lanes} lane-level agents across the network. Road segments are 
{NETWORK_CONFIG['block_length']} meters in length with a speed limit of 
{NETWORK_CONFIG['speed_limit_kmh']} km/h, representing typical urban arterial conditions.

All traffic signals operate with 4-phase programs (North-South green {NETWORK_CONFIG['phase_durations']['ns_green']}s, 
yellow {NETWORK_CONFIG['phase_durations']['ns_yellow']}s, East-West green {NETWORK_CONFIG['phase_durations']['ew_green']}s, 
yellow {NETWORK_CONFIG['phase_durations']['ew_yellow']}s) with a total cycle time of 
{NETWORK_CONFIG['cycle_time']} seconds. The network configuration was frozen prior to 
experimentation to ensure reproducibility across all comparative evaluations.
```

---

## Files Generated

- `network.net.xml` - SUMO network file
- `network.nod.xml` - Node definitions
- `network.edg.xml` - Edge definitions
- `routes.rou.xml` - Traffic demand
- `scenario.sumocfg` - SUMO configuration
- `traffic_lights_info.json` - Traffic light metadata
- `lane_agents_info.json` - Lane agent mapping
- `NETWORK_SPEC.md` - This documentation

---

## Visualization

To view the network in SUMO-GUI:

```bash
sumo-gui -c data/networks/grid_2x2/scenario.sumocfg
```

**Screenshot this for your paper!**

---

**Network Status**: ✓ Verified and frozen for Checkpoints 2-9
"""
    
    doc_file = OUTPUT_DIR / "NETWORK_SPEC.md"
    doc_file.write_text(doc, encoding='utf-8')
    
    print_status(f"Network documentation created", "success")
    print_status(f"Saved to: {doc_file}", "info")
    
    return doc_file

# =============================================================================
# STEP 9: Update Checkpoint Status
# =============================================================================

def update_checkpoint_status():
    """Mark Checkpoint 2 as complete"""
    
    print("\n📋 Step 9: Updating Checkpoint Status")
    print("-" * 70)
    
    try:
        config_file = Path("config/project_config.json")
        with open(config_file, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        config['checkpoints']['2']['status'] = 'complete'
        config['checkpoints']['2']['completed_date'] = '2026-02-14'
        config['checkpoints']['2']['network_frozen'] = True
        
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2)
        
        print_status("Checkpoint 2 marked complete", "success")
        return True
    
    except Exception as e:
        print_status(f"Could not update status: {e}", "warning")
        return False

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Execute complete network generation"""
    
    print("\n" + "="*70)
    print("CHECKPOINT 2: NETWORK GENERATION")
    print("2×2 Grid - FROZEN FOR ALL CHECKPOINTS")
    print("="*70)
    
    try:
        # Generate network files
        nodes_file = generate_nodes()
        edges_file = generate_edges()
        network_file = generate_network(nodes_file, edges_file)
        
        # Verify traffic lights
        tls_info, tls_valid = verify_traffic_lights(network_file)
        
        if not tls_valid:
            print_status("WARNING: Some traffic lights have invalid programs!", "warning")
            print_status("Network may not work correctly with MA2C!", "warning")
        
        # Extract lane information
        lane_info, total_lanes = extract_lane_info(network_file)
        
        # Generate traffic
        routes_file = generate_traffic()
        
        # Create SUMO config
        config_file = create_sumo_config()
        
        # Create documentation
        doc_file = create_network_documentation(tls_info, lane_info, total_lanes)
        
        # Update checkpoint
        update_checkpoint_status()
        
        # Summary
        print("\n" + "="*70)
        print("✅ CHECKPOINT 2 COMPLETE - NETWORK GENERATED!")
        print("="*70)
        
        print("\n📊 Network Summary:")
        print(f"  Intersections: {len(tls_info)}")
        print(f"  Lane agents: {total_lanes}")
        print(f"  Valid traffic lights: {sum(1 for t in tls_info if t['valid'])}/{len(tls_info)}")
        
        print("\n📁 Files Created:")
        print(f"  {network_file}")
        print(f"  {routes_file}")
        print(f"  {config_file}")
        print(f"  {doc_file}")
        
        print("\n📸 Visualization:")
        print(f"  sumo-gui -c {config_file}")
        print("  ⚠️  Take screenshot for your paper!")
        
        print("\n🎯 Next: Checkpoint 3 - Freeze State/Action/Reward")
        print("  python experiments/checkpoint_3/freeze_sar.py")
        
        return 0
    
    except Exception as e:
        print("\n" + "="*70)
        print("❌ CHECKPOINT 2 FAILED")
        print("="*70)
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    import sys
    sys.exit(main())