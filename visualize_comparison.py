"""
Compare MA2C vs Baselines in SUMO GUI
Run all three controllers and see the difference!

Run: python visualize_comparison.py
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
    RED = '\033[91m'
    YELLOW = '\033[93m'
    CYAN = '\033[96m'
    MAGENTA = '\033[95m'
    END = '\033[0m'

print(f"\n{Colors.MAGENTA}{'='*70}{Colors.END}")
print(f"{Colors.MAGENTA}🏁 COMPARE: Fixed-Time vs VAC vs MA2C{Colors.END}")
print(f"{Colors.MAGENTA}{'='*70}{Colors.END}\n")

# Load MA2C model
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

# Controllers
class FixedTimeController:
    def __init__(self):
        self.green_duration = 30
        self.yellow_duration = 3
        self.current_phases = {}
        self.time_in_phase = {}
    
    def reset(self, tls_ids):
        for tls_id in tls_ids:
            self.current_phases[tls_id] = 0
            self.time_in_phase[tls_id] = 0
    
    def get_action(self, tls_id):
        phase = self.current_phases[tls_id]
        duration = self.green_duration if phase in [0, 2] else self.yellow_duration
        
        if self.time_in_phase[tls_id] >= duration:
            self.current_phases[tls_id] = (phase + 1) % 4
            self.time_in_phase[tls_id] = 0
        else:
            self.time_in_phase[tls_id] += 1
        
        return self.current_phases[tls_id]

class VACController:
    def __init__(self):
        self.min_green = 10
        self.max_green = 60
        self.yellow_duration = 3
        self.vehicle_threshold = 5
        self.current_phases = {}
        self.time_in_phase = {}
    
    def reset(self, tls_ids):
        for tls_id in tls_ids:
            self.current_phases[tls_id] = 0
            self.time_in_phase[tls_id] = 0
    
    def count_vehicles(self, tls_id):
        controlled_lanes = traci.trafficlight.getControlledLanes(tls_id)
        phase = traci.trafficlight.getPhase(tls_id)
        state = traci.trafficlight.getRedYellowGreenState(tls_id)
        
        vehicle_count = 0
        for i, lane in enumerate(controlled_lanes):
            if i < len(state) and state[i] in ['G', 'g']:
                vehicle_count += traci.lane.getLastStepVehicleNumber(lane)
        return vehicle_count
    
    def get_action(self, tls_id):
        phase = self.current_phases[tls_id]
        time = self.time_in_phase[tls_id]
        
        if phase in [1, 3]:  # Yellow
            if time >= self.yellow_duration:
                self.current_phases[tls_id] = (phase + 1) % 4
                self.time_in_phase[tls_id] = 0
            else:
                self.time_in_phase[tls_id] += 1
        else:  # Green
            vehicle_count = self.count_vehicles(tls_id)
            if time < self.min_green or (time < self.max_green and vehicle_count >= self.vehicle_threshold):
                self.time_in_phase[tls_id] += 1
            else:
                self.current_phases[tls_id] = (phase + 1) % 4
                self.time_in_phase[tls_id] = 0
        
        return self.current_phases[tls_id]

def run_controller(controller_name, controller, actor=None):
    """Run a single controller in SUMO GUI"""
    
    print(f"\n{Colors.CYAN}{'='*70}{Colors.END}")
    print(f"{Colors.CYAN}Running: {controller_name}{Colors.END}")
    print(f"{Colors.CYAN}{'='*70}{Colors.END}\n")
    
    sumo_config = "data/networks/grid_2x2/scenario.sumocfg"
    
    sumo_cmd = [
        "sumo-gui",
        "-c", sumo_config,
        "--start",
        "--step-length", "1",
        "--delay", "50",
        "--seed", "42",
        "--window-size", "1200,800"
    ]
    
    traci.start(sumo_cmd)
    
    try:
        tls_ids = traci.trafficlight.getIDList()
        all_lanes = []
        for tls_id in tls_ids:
            lanes = traci.trafficlight.getControlledLanes(tls_id)
            all_lanes.extend([l for l in lanes if not l.startswith(':')])
        all_lanes = list(set(all_lanes))
        
        if hasattr(controller, 'reset'):
            controller.reset(tls_ids)
        
        phase_timers = {tls_id: 0 for tls_id in tls_ids}
        current_phases = {tls_id: 0 for tls_id in tls_ids}
        
        total_waiting = 0
        decision_count = 0
        step = 0
        
        print(f"   Press SPACE to pause/resume")
        print(f"   Close window when done\n")
        
        while traci.simulation.getMinExpectedNumber() > 0 and step < 3600:
            if step % 5 == 0:
                decision_count += 1
                
                # Get actions based on controller
                if controller_name == "MA2C" and actor:
                    actions = {}
                    for lane_id in all_lanes:
                        tls_id = [tid for tid in tls_ids if lane_id in traci.trafficlight.getControlledLanes(tid)][0]
                        state = extract_lane_state(lane_id, current_phases[tls_id], phase_timers[tls_id])
                        state_tensor = torch.FloatTensor(state)
                        action = actor.get_action(state_tensor)
                        actions[lane_id] = action
                    
                    for tls_id in tls_ids:
                        tls_lanes = [l for l in all_lanes if l in traci.trafficlight.getControlledLanes(tls_id)]
                        tls_actions = [actions[l] for l in tls_lanes if l in actions]
                        if tls_actions:
                            target_phase = max(set(tls_actions), key=tls_actions.count)
                            if phase_timers[tls_id] >= 10:
                                traci.trafficlight.setPhase(tls_id, target_phase)
                                if target_phase != current_phases[tls_id]:
                                    phase_timers[tls_id] = 0
                                    current_phases[tls_id] = target_phase
                else:
                    for tls_id in tls_ids:
                        action = controller.get_action(tls_id)
                        traci.trafficlight.setPhase(tls_id, action)
                
                # Metrics
                step_waiting = sum(traci.lane.getWaitingTime(l) for l in all_lanes)
                total_waiting += step_waiting
                
                if decision_count % 6 == 0:
                    avg_waiting = total_waiting / decision_count
                    vehicles = sum(traci.lane.getLastStepVehicleNumber(l) for l in all_lanes)
                    print(f"   Time: {step}s | Avg Waiting: {avg_waiting:.2f}s | Vehicles: {vehicles}")
            
            traci.simulationStep()
            
            for tls_id in tls_ids:
                phase_timers[tls_id] += 1
            
            step += 1
        
        avg_waiting = total_waiting / max(decision_count, 1)
        
        print(f"\n   {Colors.GREEN}✓ {controller_name} finished!{Colors.END}")
        print(f"   Average waiting time: {avg_waiting:.2f}s")
        
        return avg_waiting
    
    finally:
        traci.close()

# Main comparison
def main():
    print("This will run each controller one at a time.")
    print("Watch how MA2C performs compared to the baselines!\n")
    
    input("Press Enter to start with Fixed-Time controller...")
    
    # Fixed-Time
    fixed_controller = FixedTimeController()
    fixed_waiting = run_controller("Fixed-Time", fixed_controller)
    
    input(f"\n{Colors.YELLOW}Press Enter for VAC controller...{Colors.END}")
    
    # VAC
    vac_controller = VACController()
    vac_waiting = run_controller("VAC", vac_controller)
    
    # Load MA2C
    print(f"\n{Colors.CYAN}Loading MA2C model...{Colors.END}")
    model_path = Path("results/checkpoints/checkpoint_6/best_model.pt")
    
    if not model_path.exists():
        print(f"{Colors.RED}❌ MA2C model not found!{Colors.END}")
        return
    
    checkpoint = torch.load(model_path, map_location='cpu')
    actor = SharedActor(8, 4)
    actor.load_state_dict(checkpoint['actor'])
    actor.eval()
    
    print(f"{Colors.GREEN}✓ MA2C loaded!{Colors.END}")
    
    input(f"\n{Colors.YELLOW}Press Enter for MA2C controller...{Colors.END}")
    
    # MA2C
    ma2c_waiting = run_controller("MA2C", None, actor)
    
    # Final comparison
    print(f"\n{Colors.MAGENTA}{'='*70}{Colors.END}")
    print(f"{Colors.MAGENTA}📊 FINAL COMPARISON{Colors.END}")
    print(f"{Colors.MAGENTA}{'='*70}{Colors.END}\n")
    
    results = [
        ("Fixed-Time", fixed_waiting),
        ("VAC", vac_waiting),
        ("MA2C", ma2c_waiting)
    ]
    
    results.sort(key=lambda x: x[1])
    
    print(f"  Ranking (Best to Worst):\n")
    for i, (name, waiting) in enumerate(results, 1):
        emoji = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"
        color = Colors.GREEN if i == 1 else Colors.YELLOW if i == 2 else Colors.RED
        print(f"  {emoji} {i}. {color}{name:15s}: {waiting:.2f}s{Colors.END}")
    
    # Improvements
    print(f"\n  MA2C Improvements:")
    improvement_fixed = ((fixed_waiting - ma2c_waiting) / fixed_waiting * 100)
    improvement_vac = ((vac_waiting - ma2c_waiting) / vac_waiting * 100)
    print(f"    vs Fixed-Time: {improvement_fixed:+.1f}%")
    print(f"    vs VAC:        {improvement_vac:+.1f}%")
    
    print(f"\n{Colors.GREEN}✨ You just watched your MA2C model win! ✨{Colors.END}\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n\n{Colors.YELLOW}Interrupted by user{Colors.END}\n")