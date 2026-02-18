"""
Traffic Light Program Post-Processor
Fixes 1-phase programs to 4-phase programs AFTER network generation

Run this AFTER your network generation script completes
"""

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


def analyze_traffic_light(tls_element):
    """Analyze a traffic light to determine proper phase states"""
    
    tls_id = tls_element.get('id')
    
    # Get all connections controlled by this TLS
    connections = []
    for connection in tls_element.findall('.//connection'):
        connections.append({
            'from': connection.get('from'),
            'to': connection.get('to'),
            'fromLane': connection.get('fromLane'),
            'toLane': connection.get('toLane'),
            'linkIndex': int(connection.get('linkIndex', 0))
        })
    
    # Determine number of links (controlled lanes)
    num_links = max([c['linkIndex'] for c in connections]) + 1 if connections else 8
    
    return num_links, connections


def create_4phase_program(num_links, tls_id):
    """
    Create a proper 4-phase program for a traffic light
    
    Args:
        num_links: Number of controlled lanes/links
        tls_id: Traffic light ID
    
    Returns:
        List of phase dictionaries
    """
    
    # Default state: all red
    all_red = 'r' * num_links
    
    # For a standard 4-approach intersection with 2 lanes each (8 total):
    # We need to identify which links correspond to which movements
    
    # Standard pattern for 8-link intersection:
    # Links 0-1: One direction (e.g., East)
    # Links 2-3: Perpendicular (e.g., North)  
    # Links 4-5: Opposite to 0-1 (e.g., West)
    # Links 6-7: Opposite to 2-3 (e.g., South)
    
    if num_links == 8:
        # Phase 0: NS Green (links 2,3,6,7)
        phase_0_state = 'rrGGrrGG'
        
        # Phase 1: NS Yellow
        phase_1_state = 'rryyrryy'
        
        # Phase 2: EW Green (links 0,1,4,5)
        phase_2_state = 'GGrrGGrr'
        
        # Phase 3: EW Yellow
        phase_3_state = 'yyrryyрr'
        
    elif num_links == 12:
        # 12-link intersection (3 lanes per approach)
        phase_0_state = 'rrrGGGrrrGGG'
        phase_1_state = 'rrryyyrrryуy'
        phase_2_state = 'GGGrrrGGGrrr'
        phase_3_state = 'yyyrrryyyrrr'
        
    else:
        # Generic: alternate between two groups
        mid = num_links // 2
        
        phase_0_list = ['r'] * num_links
        for i in range(mid, num_links):
            phase_0_list[i] = 'G'
        phase_0_state = ''.join(phase_0_list)
        
        phase_1_list = ['r'] * num_links
        for i in range(mid, num_links):
            phase_1_list[i] = 'y'
        phase_1_state = ''.join(phase_1_list)
        
        phase_2_list = ['r'] * num_links
        for i in range(mid):
            phase_2_list[i] = 'G'
        phase_2_state = ''.join(phase_2_list)
        
        phase_3_list = ['r'] * num_links
        for i in range(mid):
            phase_3_list[i] = 'y'
        phase_3_state = ''.join(phase_3_list)
    
    # Create 4-phase program
    phases = [
        {'duration': '30', 'state': phase_0_state, 'name': 'NS-Green'},
        {'duration': '3', 'state': phase_1_state, 'name': 'NS-Yellow'},
        {'duration': '30', 'state': phase_2_state, 'name': 'EW-Green'},
        {'duration': '3', 'state': phase_3_state, 'name': 'EW-Yellow'},
    ]
    
    return phases


def fix_traffic_light_programs(network_file):
    """Fix all traffic light programs in the network"""
    
    print(f"\n{'='*70}")
    print("FIXING TRAFFIC LIGHT PROGRAMS")
    print(f"{'='*70}\n")
    
    print_status(f"Loading network: {network_file}", "info")
    
    # Parse network
    tree = ET.parse(network_file)
    root = tree.getroot()
    
    # Find all traffic lights
    tls_elements = root.findall('tlLogic')
    
    if not tls_elements:
        print_status("No traffic lights found in network!", "error")
        return False
    
    print_status(f"Found {len(tls_elements)} traffic lights", "info")
    
    # Process each traffic light
    fixed_count = 0
    
    for tls in tls_elements:
        tls_id = tls.get('id')
        
        # Check current phases
        current_phases = tls.findall('phase')
        num_current_phases = len(current_phases)
        
        print(f"\n  Processing {tls_id}:")
        print_status(f"Current phases: {num_current_phases}", "info")
        
        if num_current_phases == 4:
            print_status(f"Already has 4 phases - skipping", "success")
            continue
        
        # Determine number of links from first phase state
        if current_phases:
            num_links = len(current_phases[0].get('state', ''))
        else:
            # Default to 8 for standard intersection
            num_links = 8
        
        print_status(f"Number of controlled links: {num_links}", "info")
        
        # Create 4-phase program
        new_phases = create_4phase_program(num_links, tls_id)
        
        # Remove old phases
        for phase in current_phases:
            tls.remove(phase)
        
        # Add new phases
        for phase_data in new_phases:
            phase_elem = ET.SubElement(tls, 'phase')
            phase_elem.set('duration', phase_data['duration'])
            phase_elem.set('state', phase_data['state'])
        
        print_status(f"Fixed! Now has 4 phases", "success")
        fixed_count += 1
    
    # Save modified network
    backup_file = network_file.parent / f"{network_file.stem}_backup.net.xml"
    print(f"\n  Creating backup: {backup_file}")
    import shutil
    shutil.copy(network_file, backup_file)
    
    # Write fixed network
    tree.write(network_file, encoding='UTF-8', xml_declaration=True)
    
    print(f"\n{'='*70}")
    print_status(f"FIXED {fixed_count} traffic lights!", "success")
    print(f"{'='*70}\n")
    
    return True


def verify_fix(network_file):
    """Verify that all traffic lights now have 4 phases"""
    
    print("\n📋 Verification:")
    print("-" * 70)
    
    tree = ET.parse(network_file)
    root = tree.getroot()
    
    all_valid = True
    
    for tls in root.findall('tlLogic'):
        tls_id = tls.get('id')
        phases = tls.findall('phase')
        num_phases = len(phases)
        
        is_valid = (num_phases == 4)
        status = "success" if is_valid else "error"
        
        print_status(f"{tls_id}: {num_phases} phases", status)
        
        if not is_valid:
            all_valid = False
    
    print("-" * 70)
    
    if all_valid:
        print_status("✓ All traffic lights now have 4 phases!", "success")
    else:
        print_status("✗ Some traffic lights still invalid", "error")
    
    return all_valid


def update_traffic_lights_info(network_file):
    """Update the traffic_lights_info.json file"""
    
    tree = ET.parse(network_file)
    root = tree.getroot()
    
    tls_info = []
    
    for tls in root.findall('tlLogic'):
        tls_id = tls.get('id')
        phases = tls.findall('phase')
        
        phase_details = []
        for i, phase in enumerate(phases):
            phase_details.append({
                'index': i,
                'duration': float(phase.get('duration')),
                'state': phase.get('state')
            })
        
        tls_info.append({
            'id': tls_id,
            'num_phases': len(phases),
            'phases': phase_details,
            'valid': (len(phases) == 4)
        })
    
    # Save updated info
    info_file = network_file.parent / "traffic_lights_info.json"
    with open(info_file, 'w', encoding='utf-8') as f:
        json.dump(tls_info, f, indent=2)
    
    print_status(f"Updated: {info_file}", "info")


def main():
    """Main execution"""
    
    # Network file path
    network_file = Path("data/networks/grid_2x2/network.net.xml")
    
    if not network_file.exists():
        print_status(f"Network file not found: {network_file}", "error")
        print("\nPlease run the network generation script first!")
        return 1
    
    print("\n" + "="*70)
    print("TRAFFIC LIGHT PROGRAM POST-PROCESSOR")
    print("Fixing 1-phase programs → 4-phase programs")
    print("="*70)
    
    # Fix the network
    success = fix_traffic_light_programs(network_file)
    
    if not success:
        return 1
    
    # Verify the fix
    all_valid = verify_fix(network_file)
    
    if not all_valid:
        print_status("\nWarning: Not all traffic lights were fixed!", "warning")
        return 1
    
    # Update info file
    update_traffic_lights_info(network_file)
    
    print("\n" + "="*70)
    print("✅ POST-PROCESSING COMPLETE!")
    print("="*70)
    
    print("\n📸 Verify in SUMO GUI:")
    print("  sumo-gui -c data/networks/grid_2x2/scenario.sumocfg")
    print("  Right-click intersection → Traffic Light Show")
    print("  Should see 4 phases cycling!")
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())