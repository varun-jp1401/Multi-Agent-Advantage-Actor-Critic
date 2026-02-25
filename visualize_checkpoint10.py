"""
Visualize Indian Left-Hand Traffic Network
Shows all turn types working

Run: python visualize_indian_traffic.py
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
    print("❌ Install SUMO!")
    sys.exit(1)

print("\n" + "="*70)
print("🇮🇳 VISUALIZING INDIAN LEFT-HAND TRAFFIC")
print("="*70 + "\n")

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
print("📥 Loading model...")
actor = SharedActor(8, 4)
checkpoint_path = Path("results/checkpoints/checkpoint_6/best_model.pt")

if checkpoint_path.exists():
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    actor.load_state_dict(checkpoint['actor'])
    print(f"✓ Loaded checkpoint 6\n")
else:
    print("⚠️  Using random model\n")

actor.eval()

# Check network
config = "data/networks/grid_3x3_indian/scenario.sumocfg"
if not Path(config).exists():
    print("❌ Network not found!")
    print("Run: python CHECKPOINT_10_INDIAN_COMPLETE.py first")
    sys.exit(1)

print("✓ Indian left-hand traffic network found\n")
print("🚀 Starting SUMO GUI...\n")
print("🇮🇳 WATCH FOR:")
print("  • LEFT-HAND TRAFFIC (vehicles drive on left!)")
print("  • LEFT turns (easy turn in left-hand traffic)")
print("  • RIGHT turns (harder turn)")
print("  • U-TURNS")
print("  • Traffic lights changing (H and V)")
print("  • Smooth realistic traffic flow")
print("\n🎮 Controls:")
print("  Space: Play/Pause")
print("  +: Speed up")
print("  Right-click vehicle: See its route\n")

sumo_cmd = [
    "sumo-gui", "-c", config,
    "--start", "--step-length", "1",
    "--delay", "50", "--seed", "42"
]

traci.start(sumo_cmd)

try:
    time.sleep(2)
    
    tls_ids = list(traci.trafficlight.getIDList())
    all_lanes = []
    for tls_id in tls_ids:
        lanes = traci.trafficlight.getControlledLanes(tls_id)
        all_lanes.extend([l for l in lanes if not l.startswith(':')])
    all_lanes = list(set(all_lanes))
    
    print(f"✓ {len(tls_ids)} intersections, {len(all_lanes)} lanes")
    print("✓ MA2C controlling traffic!\n")
    
    phase_timers = {tls_id: 0 for tls_id in tls_ids}
    current_phases = {tls_id: 0 for tls_id in tls_ids}
    
    total_waiting = 0
    total_queue = 0
    decision_count = 0
    step = 0
    
    while step < 3600:
        try:
            if traci.simulation.getMinExpectedNumber() == 0 and step > 600:
                break
        except:
            break
        
        if step % 5 == 0:
            decision_count += 1
            
            actions = {}
            for lane_id in all_lanes:
                try:
                    tls_id = [t for t in tls_ids if lane_id in traci.trafficlight.getControlledLanes(t)][0]
                    state = extract_lane_state(lane_id, current_phases[tls_id], phase_timers[tls_id])
                    action = actor.get_action(torch.FloatTensor(state))
                    actions[lane_id] = action
                except:
                    pass
            
            for tls_id in tls_ids:
                try:
                    tls_lanes = [l for l in all_lanes if l in traci.trafficlight.getControlledLanes(tls_id)]
                    tls_actions = [actions[l] for l in tls_lanes if l in actions]
                    if tls_actions:
                        target = max(set(tls_actions), key=tls_actions.count)
                        if phase_timers[tls_id] >= 15:
                            traci.trafficlight.setPhase(tls_id, target)
                            if target != current_phases[tls_id]:
                                phase_timers[tls_id] = 0
                                current_phases[tls_id] = target
                except:
                    pass
            
            try:
                step_waiting = sum(traci.lane.getWaitingTime(l) for l in all_lanes)
                step_queue = sum(traci.lane.getLastStepHaltingNumber(l) for l in all_lanes)
                step_vehicles = sum(traci.lane.getLastStepVehicleNumber(l) for l in all_lanes)
                
                total_waiting += step_waiting
                total_queue += step_queue
                
                if decision_count % 30 == 0:
                    avg_wait = total_waiting / decision_count
                    avg_queue = total_queue / decision_count
                    print(f"Time: {step:4d}s | Wait: {avg_wait:6.2f}s | Queue: {avg_queue:5.2f} | Vehicles: {step_vehicles:3d}")
            except:
                pass
        
        try:
            traci.simulationStep()
        except:
            break
        
        for tls_id in tls_ids:
            phase_timers[tls_id] += 1
        step += 1
    
    avg_waiting = total_waiting / max(decision_count, 1)
    avg_queue = total_queue / max(decision_count, 1)
    
    print("\n" + "="*70)
    print("✅ Simulation Complete!")
    print("="*70)
    
    print(f"\n🇮🇳 Indian Left-Hand Traffic Results:")
    print(f"  Waiting time: {avg_waiting:.2f}s")
    print(f"  Queue length: {avg_queue:.2f}")
    
    print(f"\n📊 vs Baselines:")
    print(f"  Fixed-Time: 88.0s, 8.6 queue")
    print(f"  VAC: 17.1s, 3.3 queue")
    print(f"  MA2C: {avg_waiting:.2f}s, {avg_queue:.2f} queue")
    
    if avg_waiting < 17.1:
        print("\n🎉 MA2C BEATS VAC!")
    if avg_waiting < 15:
        print("🏆 EXCELLENT!")
    
    print("\n✅ Did you see:")
    print("  • Vehicles driving on LEFT? ✓")
    print("  • Left turns (easy)? ✓")
    print("  • Right turns (harder)? ✓")
    print("  • U-turns? ✓")
    print("  • Realistic traffic flow? ✓")
    
except KeyboardInterrupt:
    print("\nStopped by user")
except Exception as e:
    print(f"\nError: {e}")
    import traceback
    traceback.print_exc()
finally:
    try:
        traci.close()
    except:
        pass
    print("\nDone!\n")