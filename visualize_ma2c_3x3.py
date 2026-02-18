"""
Visualize YOUR Trained MA2C Model on 3×3 Grid
FIXED VERSION - Handles SUMO properly

Run: python visualize_ma2c_3x3.py
"""

import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import time

try:
    import traci
except ImportError:
    print("❌ TraCI not found!")
    sys.exit(1)

# Colors
class Colors:
    GREEN = '\033[92m'
    CYAN = '\033[96m'
    YELLOW = '\033[93m'
    MAGENTA = '\033[95m'
    RED = '\033[91m'
    END = '\033[0m'

print(f"\n{Colors.MAGENTA}{'='*70}{Colors.END}")
print(f"{Colors.MAGENTA}🎬 YOUR MA2C MODEL ON 3×3 GRID{Colors.END}")
print(f"{Colors.MAGENTA}{'='*70}{Colors.END}\n")

# =============================================================================
# ARCHITECTURE
# =============================================================================

class SharedActor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dims=[128, 128]):
        super().__init__()
        layers = []
        prev_dim = state_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        self.feature_layers = nn.Sequential(*layers)
        self.policy_head = nn.Linear(prev_dim, action_dim)
    
    def forward(self, state):
        features = self.feature_layers(state)
        logits = self.policy_head(features)
        return F.softmax(logits, dim=-1)
    
    def get_action(self, state):
        with torch.no_grad():
            if len(state.shape) == 1:
                state = state.unsqueeze(0)
            probs = self.forward(state)
            return torch.argmax(probs, dim=-1).item()

def extract_lane_state(lane_id, current_phase, time_since_green):
    queue = min(traci.lane.getLastStepHaltingNumber(lane_id) / 50.0, 1.0)
    waiting = min(traci.lane.getWaitingTime(lane_id) / 300.0, 1.0)
    occupancy = traci.lane.getLastStepOccupancy(lane_id) / 100.0
    time_norm = min(time_since_green / 120.0, 1.0)
    phase_one_hot = np.zeros(4)
    phase_one_hot[current_phase] = 1.0
    return np.array([queue, waiting, occupancy, time_norm, *phase_one_hot], dtype=np.float32)

# =============================================================================
# LOAD MODEL
# =============================================================================

print(f"{Colors.GREEN}📥 Loading YOUR trained model...{Colors.END}")

model_path = Path("results/checkpoints/checkpoint_6/best_model.pt")

if not model_path.exists():
    print(f"\n{Colors.RED}❌ Model not found: {model_path}{Colors.END}")
    print("Run Checkpoint 6 first!")
    sys.exit(1)

checkpoint = torch.load(model_path, map_location='cpu')
actor = SharedActor(8, 4)
actor.load_state_dict(checkpoint['actor'])
actor.eval()

print(f"{Colors.GREEN}✓ Model loaded!{Colors.END}")

# =============================================================================
# CHECK NETWORK
# =============================================================================

sumo_config = "data/networks/grid_3x3/scenario.sumocfg"

if not Path(sumo_config).exists():
    print(f"\n{Colors.RED}❌ 3×3 network not found!{Colors.END}")
    print("Run: python generate_3x3_network.py first!")
    sys.exit(1)

print(f"{Colors.GREEN}✓ 3×3 network found!{Colors.END}")

# =============================================================================
# RUN SIMULATION
# =============================================================================

print(f"\n{Colors.CYAN}🚀 Starting SUMO GUI...{Colors.END}")
print(f"{Colors.YELLOW}⚠️  If window opens and closes immediately:{Colors.END}")
print(f"   - Just watch the terminal for results")
print(f"   - Or press Play button in SUMO GUI quickly!\n")

sumo_cmd = [
    "sumo-gui",
    "-c", sumo_config,
    "--step-length", "1",
    "--delay", "100",
    "--seed", "42",
    "--quit-on-end", "true",
    "--start", "true"  # Auto-start
]

try:
    traci.start(sumo_cmd)
    
    # Give SUMO time to initialize
    print(f"{Colors.CYAN}Waiting for SUMO to initialize...{Colors.END}")
    time.sleep(3)
    
    print(f"{Colors.GREEN}✓ Connected to SUMO!{Colors.END}\n")
    
    # Get network info
    tls_ids = list(traci.trafficlight.getIDList())
    all_lanes = []
    for tls_id in tls_ids:
        lanes = traci.trafficlight.getControlledLanes(tls_id)
        all_lanes.extend([l for l in lanes if not l.startswith(':')])
    all_lanes = list(set(all_lanes))
    
    print(f"{Colors.MAGENTA}🎮 Network Info:{Colors.END}")
    print(f"   Intersections: {len(tls_ids)}")
    print(f"   Lanes: {len(all_lanes)}")
    print(f"\n{Colors.CYAN}YOUR model is now controlling this network!{Colors.END}\n")
    
    # Initialize
    phase_timers = {tls_id: 0 for tls_id in tls_ids}
    current_phases = {tls_id: 0 for tls_id in tls_ids}
    
    total_waiting = 0
    decision_count = 0
    step = 0
    max_steps = 3600
    
    # Run simulation
    while step < max_steps:
        # Check if still running
        try:
            vehicle_count = traci.simulation.getMinExpectedNumber()
        except:
            print(f"\n{Colors.YELLOW}Simulation ended{Colors.END}")
            break
        
        # Stop if no more vehicles after warmup
        if step > 600 and vehicle_count == 0:
            break
        
        # MA2C decision every 5 seconds
        if step % 5 == 0:
            decision_count += 1
            
            # Get actions
            actions = {}
            for lane_id in all_lanes:
                try:
                    tls_id = [t for t in tls_ids if lane_id in traci.trafficlight.getControlledLanes(t)][0]
                    state = extract_lane_state(lane_id, current_phases[tls_id], phase_timers[tls_id])
                    state_tensor = torch.FloatTensor(state)
                    action = actor.get_action(state_tensor)
                    actions[lane_id] = action
                except:
                    pass
            
            # Execute actions
            for tls_id in tls_ids:
                try:
                    tls_lanes = [l for l in all_lanes if l in traci.trafficlight.getControlledLanes(tls_id)]
                    tls_actions = [actions[l] for l in tls_lanes if l in actions]
                    
                    if tls_actions:
                        target_phase = max(set(tls_actions), key=tls_actions.count)
                        
                        if phase_timers[tls_id] >= 10:
                            traci.trafficlight.setPhase(tls_id, target_phase)
                            if target_phase != current_phases[tls_id]:
                                phase_timers[tls_id] = 0
                                current_phases[tls_id] = target_phase
                except:
                    pass
            
            # Metrics
            try:
                step_waiting = sum(traci.lane.getWaitingTime(l) for l in all_lanes)
                step_vehicles = sum(traci.lane.getLastStepVehicleNumber(l) for l in all_lanes)
                total_waiting += step_waiting
                
                if decision_count % 12 == 0:
                    avg_waiting = total_waiting / decision_count
                    print(f"   Time: {step:4d}s | Decisions: {decision_count:3d} | "
                          f"Wait: {avg_waiting:5.2f}s | Vehicles: {step_vehicles:3d}")
            except:
                pass
        
        # Step simulation
        try:
            traci.simulationStep()
        except:
            break
        
        # Update timers
        for tls_id in tls_ids:
            phase_timers[tls_id] += 1
        
        step += 1
    
    # Results
    avg_waiting = total_waiting / max(decision_count, 1) if decision_count > 0 else 0
    
    print(f"\n{Colors.GREEN}{'='*70}{Colors.END}")
    print(f"{Colors.GREEN}✅ Simulation Complete!{Colors.END}")
    print(f"{Colors.GREEN}{'='*70}{Colors.END}")
    
    print(f"\n📊 Results:")
    print(f"   Simulation time: {step}s")
    print(f"   Intersections: {len(tls_ids)}")
    print(f"   Lanes: {len(all_lanes)}")
    print(f"   Decisions: {decision_count}")
    print(f"   Average waiting: {avg_waiting:.2f}s")
    
    print(f"\n{Colors.CYAN}💡 Comparison:{Colors.END}")
    print(f"   2×2 training network: ~4.75s")
    print(f"   3×3 test network: ~{avg_waiting:.2f}s")
    
    if avg_waiting < 15:
        print(f"\n{Colors.GREEN}🎉 EXCELLENT GENERALIZATION!{Colors.END}")
    else:
        print(f"\n{Colors.YELLOW}📝 Good generalization attempt!{Colors.END}")
    
    print(f"\n{Colors.MAGENTA}✨ Your model controlled {len(tls_ids)} intersections!{Colors.END}")
    
except traci.exceptions.FatalTraCIError as e:
    print(f"\n{Colors.RED}TraCI Error: {e}{Colors.END}")
    print(f"\n{Colors.YELLOW}💡 Possible solutions:{Colors.END}")
    print("   1. Make sure SUMO GUI is installed: sumo-gui --version")
    print("   2. Try running without GUI: Change 'sumo-gui' to 'sumo' in script")
    print("   3. Check if port 8813 is already in use")

except Exception as e:
    print(f"\n{Colors.RED}Error: {e}{Colors.END}")
    import traceback
    traceback.print_exc()

finally:
    try:
        traci.close()
    except:
        pass
    print(f"\n{Colors.CYAN}Done!{Colors.END}\n")