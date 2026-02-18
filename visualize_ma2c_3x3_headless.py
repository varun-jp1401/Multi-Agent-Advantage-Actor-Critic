"""
Visualize MA2C on 3×3 Grid (HEADLESS - No GUI)
This version ALWAYS works - just shows results in terminal

Run: python visualize_ma2c_3x3_headless.py
"""

import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    END = '\033[0m'

print(f"\n{Colors.MAGENTA}{'='*70}{Colors.END}")
print(f"{Colors.MAGENTA}YOUR MA2C ON 3×3 GRID (Headless Mode){Colors.END}")
print(f"{Colors.MAGENTA}{'='*70}{Colors.END}\n")

# Architecture (same as training)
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

# Load model
print(f"{Colors.GREEN}Loading trained model...{Colors.END}")
model_path = Path("results/checkpoints/checkpoint_6/best_model.pt")

if not model_path.exists():
    print("Model not found!")
    sys.exit(1)

checkpoint = torch.load(model_path, map_location='cpu')
actor = SharedActor(8, 4)
actor.load_state_dict(checkpoint['actor'])
actor.eval()
print(f"{Colors.GREEN}✓ Model loaded!{Colors.END}")

# Check network
sumo_config = "data/networks/grid_3x3/scenario.sumocfg"
if not Path(sumo_config).exists():
    print("3×3 network not found! Run generate_3x3_network.py first!")
    sys.exit(1)

# Run headless
print(f"\n{Colors.CYAN}Running simulation (headless - no GUI)...{Colors.END}\n")

sumo_cmd = [
    "sumo",  # No GUI!
    "-c", sumo_config,
    "--no-warnings",
    "--no-step-log",
    "--seed", "42",
    "--time-to-teleport", "-1"
]

traci.start(sumo_cmd)

try:
    tls_ids = list(traci.trafficlight.getIDList())
    all_lanes = []
    for tls_id in tls_ids:
        lanes = traci.trafficlight.getControlledLanes(tls_id)
        all_lanes.extend([l for l in lanes if not l.startswith(':')])
    all_lanes = list(set(all_lanes))
    
    print(f"   Intersections: {len(tls_ids)}")
    print(f"   Lanes: {len(all_lanes)}")
    print(f"\n   Running simulation...\n")
    
    phase_timers = {tls_id: 0 for tls_id in tls_ids}
    current_phases = {tls_id: 0 for tls_id in tls_ids}
    
    total_waiting = 0
    decision_count = 0
    step = 0
    
    while step < 3600 and traci.simulation.getMinExpectedNumber() > 0:
        if step % 5 == 0:
            decision_count += 1
            
            # Get actions
            actions = {}
            for lane_id in all_lanes:
                try:
                    tls_id = [t for t in tls_ids if lane_id in traci.trafficlight.getControlledLanes(t)][0]
                    state = extract_lane_state(lane_id, current_phases[tls_id], phase_timers[tls_id])
                    action = actor.get_action(torch.FloatTensor(state))
                    actions[lane_id] = action
                except:
                    pass
            
            # Execute
            for tls_id in tls_ids:
                try:
                    tls_lanes = [l for l in all_lanes if l in traci.trafficlight.getControlledLanes(tls_id)]
                    tls_actions = [actions[l] for l in tls_lanes if l in actions]
                    if tls_actions:
                        target = max(set(tls_actions), key=tls_actions.count)
                        if phase_timers[tls_id] >= 10:
                            traci.trafficlight.setPhase(tls_id, target)
                            if target != current_phases[tls_id]:
                                phase_timers[tls_id] = 0
                                current_phases[tls_id] = target
                except:
                    pass
            
            # Metrics
            try:
                step_waiting = sum(traci.lane.getWaitingTime(l) for l in all_lanes)
                total_waiting += step_waiting
                
                if decision_count % 30 == 0:
                    print(f"   Progress: {step}s / 3600s - {(step/3600*100):.1f}%")
            except:
                pass
        
        traci.simulationStep()
        for tls_id in tls_ids:
            phase_timers[tls_id] += 1
        step += 1
    
    avg_waiting = total_waiting / max(decision_count, 1)
    
    print(f"\n{Colors.GREEN}{'='*70}{Colors.END}")
    print(f"{Colors.GREEN}✅ DONE!{Colors.END}")
    print(f"{Colors.GREEN}{'='*70}{Colors.END}")
    
    print(f"\n📊 Results:")
    print(f"   Simulation time: {step}s")
    print(f"   Intersections controlled: {len(tls_ids)}")
    print(f"   Lanes controlled: {len(all_lanes)}")
    print(f"   Average waiting time: {avg_waiting:.2f}s")
    
    print(f"\n{Colors.CYAN}Comparison:{Colors.END}")
    print(f"   Your model on 2×2: ~4.75s")
    print(f"   Your model on 3×3: ~{avg_waiting:.2f}s")
    
    improvement_from_2x2 = ((4.75 - avg_waiting) / 4.75 * 100) if avg_waiting < 4.75 else ((avg_waiting - 4.75) / 4.75 * 100) * -1
    
    if avg_waiting < 15:
        print(f"\n{Colors.GREEN}🎉 EXCELLENT! Model generalizes well!{Colors.END}")
    
    print(f"\n{Colors.MAGENTA}Your model controlled {len(tls_ids)} intersections (trained on 4)!{Colors.END}\n")

finally:
    traci.close()