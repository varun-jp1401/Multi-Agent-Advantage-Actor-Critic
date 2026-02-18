"""
Checkpoint 4: Baseline Controllers Implementation
Purpose: Implement Fixed-Time and VAC controllers for comparison
Paper Section: Experimental Setup - Baseline Methods

⚠️ IMPORTANT: These baselines use the FROZEN reward function from Checkpoint 3

Run: python experiments/checkpoint_4/checkpoint_4_baselines.py
"""

import json
import sys
from pathlib import Path
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# Try to import TraCI
try:
    import traci
except ImportError:
    print("⚠️  TraCI not found. Make sure SUMO is installed.")
    sys.exit(1)

# Colors for output
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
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
# LOAD FROZEN SAR CONFIGURATION
# =============================================================================

def load_sar_config():
    """Load frozen SAR configuration from Checkpoint 3"""
    
    config_file = Path("config/sar_config_FROZEN.json")
    
    if not config_file.exists():
        print_status("SAR config not found! Run Checkpoint 3 first.", "error")
        sys.exit(1)
    
    with open(config_file, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    print_status(f"Loaded frozen SAR config", "success")
    return config

# =============================================================================
# REWARD CALCULATOR (Using Frozen Reward Function)
# =============================================================================

class RewardCalculator:
    """Calculate rewards using frozen reward function from Checkpoint 3"""
    
    def __init__(self, sar_config):
        """
        Args:
            sar_config: Frozen SAR configuration
        """
        # Extract reward weights from config
        reward_func = sar_config['reward_function']
        self.alpha = reward_func['components'][0]['weight_value']  # waiting time
        self.beta = reward_func['components'][1]['weight_value']   # queue length
        
        print(f"  Reward weights: α={self.alpha}, β={self.beta}")
    
    def calculate_reward(self, lane_id):
        """
        Calculate reward for a single lane
        Formula: r = -(α × waiting_time + β × queue_length)
        """
        waiting_time = traci.lane.getWaitingTime(lane_id)
        queue_length = traci.lane.getLastStepHaltingNumber(lane_id)
        
        reward = -(self.alpha * waiting_time + self.beta * queue_length)
        return reward
    
    def calculate_total_reward(self, lane_ids):
        """Calculate total reward across all lanes"""
        total_reward = sum(self.calculate_reward(lid) for lid in lane_ids)
        return total_reward

# =============================================================================
# METRICS COLLECTOR
# =============================================================================

class MetricsCollector:
    """Collect traffic metrics during evaluation"""
    
    def __init__(self, lane_ids):
        self.lane_ids = lane_ids
        self.reset()
    
    def reset(self):
        """Reset metrics for new episode"""
        self.waiting_times = []
        self.queue_lengths = []
        self.throughputs = []
        self.rewards = []
    
    def collect_step(self, reward_calculator):
        """Collect metrics for current step"""
        total_waiting = 0
        total_queue = 0
        total_vehicles = 0
        
        for lane_id in self.lane_ids:
            total_waiting += traci.lane.getWaitingTime(lane_id)
            total_queue += traci.lane.getLastStepHaltingNumber(lane_id)
            total_vehicles += traci.lane.getLastStepVehicleNumber(lane_id)
        
        # Calculate reward
        reward = reward_calculator.calculate_total_reward(self.lane_ids)
        
        self.waiting_times.append(total_waiting)
        self.queue_lengths.append(total_queue)
        self.throughputs.append(total_vehicles)
        self.rewards.append(reward)
    
    def get_episode_summary(self):
        """Get summary statistics for episode"""
        return {
            'avg_waiting_time': np.mean(self.waiting_times),
            'avg_queue_length': np.mean(self.queue_lengths),
            'total_throughput': sum(self.throughputs),
            'total_reward': sum(self.rewards),
            'avg_reward': np.mean(self.rewards)
        }

# =============================================================================
# BASELINE 1: FIXED-TIME CONTROLLER
# =============================================================================

class FixedTimeController:
    """
    Fixed-Time Traffic Signal Controller
    Cycles through phases with predetermined durations
    """
    
    def __init__(self, config):
        """
        Args:
            config: Configuration dictionary
        """
        self.green_duration = 30  # Fixed green time
        self.yellow_duration = 3   # Fixed yellow time
        
        # Phase timing tracking
        self.current_phases = {}
        self.time_in_phase = {}
        
        print(f"  Green time: {self.green_duration}s")
        print(f"  Yellow time: {self.yellow_duration}s")
    
    def reset(self, tls_ids):
        """Reset controller for new episode"""
        for tls_id in tls_ids:
            self.current_phases[tls_id] = 0
            self.time_in_phase[tls_id] = 0
    
    def get_action(self, tls_id):
        """
        Get action for traffic light (deterministic cycle)
        Returns phase index (0-3)
        """
        # Determine current phase duration
        phase = self.current_phases[tls_id]
        
        if phase in [0, 2]:  # Green phases
            duration = self.green_duration
        else:  # Yellow phases (1, 3)
            duration = self.yellow_duration
        
        # Check if time to switch
        if self.time_in_phase[tls_id] >= duration:
            # Move to next phase (cycle through 0,1,2,3)
            self.current_phases[tls_id] = (phase + 1) % 4
            self.time_in_phase[tls_id] = 0
        else:
            self.time_in_phase[tls_id] += 1
        
        return self.current_phases[tls_id]

# =============================================================================
# BASELINE 2: VEHICLE ACTUATED CONTROL (VAC)
# =============================================================================

class VACController:
    """
    Vehicle Actuated Control (VAC)
    Extends green time based on vehicle presence
    """
    
    def __init__(self, config):
        """
        Args:
            config: Configuration dictionary
        """
        self.min_green = 10       # Minimum green time
        self.max_green = 60       # Maximum green time
        self.yellow_duration = 3  # Fixed yellow time
        self.vehicle_threshold = 5  # Vehicles needed to extend green
        
        # State tracking
        self.current_phases = {}
        self.time_in_phase = {}
        self.phase_vehicle_counts = {}
        
        print(f"  Min green: {self.min_green}s")
        print(f"  Max green: {self.max_green}s")
        print(f"  Vehicle threshold: {self.vehicle_threshold}")
    
    def reset(self, tls_ids):
        """Reset controller for new episode"""
        for tls_id in tls_ids:
            self.current_phases[tls_id] = 0
            self.time_in_phase[tls_id] = 0
            self.phase_vehicle_counts[tls_id] = 0
    
    def count_vehicles_on_green(self, tls_id):
        """Count vehicles on lanes that currently have green light"""
        controlled_lanes = traci.trafficlight.getControlledLanes(tls_id)
        phase = traci.trafficlight.getPhase(tls_id)
        state = traci.trafficlight.getRedYellowGreenState(tls_id)
        
        vehicle_count = 0
        
        for i, lane in enumerate(controlled_lanes):
            if i < len(state) and state[i] in ['G', 'g']:
                vehicle_count += traci.lane.getLastStepVehicleNumber(lane)
        
        return vehicle_count
    
    def should_extend_green(self, tls_id):
        """Determine if green phase should be extended"""
        phase = self.current_phases[tls_id]
        time = self.time_in_phase[tls_id]
        
        # Only extend green phases (not yellow)
        if phase not in [0, 2]:
            return False
        
        # Must satisfy minimum green
        if time < self.min_green:
            return True
        
        # Already at maximum
        if time >= self.max_green:
            return False
        
        # Check vehicle presence
        vehicle_count = self.count_vehicles_on_green(tls_id)
        
        # Extend if vehicles present
        return vehicle_count >= self.vehicle_threshold
    
    def get_action(self, tls_id):
        """
        Get action based on vehicle actuation logic
        Returns phase index (0-3)
        """
        phase = self.current_phases[tls_id]
        time = self.time_in_phase[tls_id]
        
        # Yellow phases have fixed duration
        if phase in [1, 3]:
            if time >= self.yellow_duration:
                self.current_phases[tls_id] = (phase + 1) % 4
                self.time_in_phase[tls_id] = 0
            else:
                self.time_in_phase[tls_id] += 1
        
        # Green phases: check if should extend
        else:
            if self.should_extend_green(tls_id):
                self.time_in_phase[tls_id] += 1
            else:
                # Switch to yellow
                self.current_phases[tls_id] = (phase + 1) % 4
                self.time_in_phase[tls_id] = 0
        
        return self.current_phases[tls_id]

# =============================================================================
# EVALUATION FRAMEWORK
# =============================================================================

def run_baseline_evaluation(controller, controller_name, num_episodes=5):
    """
    Run baseline controller evaluation
    
    Args:
        controller: Controller instance (FixedTime or VAC)
        controller_name: Name for logging
        num_episodes: Number of evaluation episodes
    
    Returns:
        results: Dictionary of performance metrics
    """
    print(f"\n{Colors.CYAN}{'='*70}{Colors.END}")
    print(f"{Colors.CYAN}EVALUATING: {controller_name}{Colors.END}")
    print(f"{Colors.CYAN}{'='*70}{Colors.END}\n")
    
    # SUMO configuration
    sumo_config = "data/networks/grid_2x2/scenario.sumocfg"
    
    if not Path(sumo_config).exists():
        print_status(f"SUMO config not found: {sumo_config}", "error")
        print_status("Run Checkpoint 2 first to generate network!", "error")
        return None
    
    # Load SAR config for reward calculation
    sar_config = load_sar_config()
    reward_calculator = RewardCalculator(sar_config)
    
    # Storage for all episodes
    all_episode_results = []
    
    for episode in range(num_episodes):
        print(f"\n📊 Episode {episode + 1}/{num_episodes}")
        print("-" * 70)
        
        # Start SUMO
        sumo_cmd = [
            "sumo",
            "-c", sumo_config,
            "--no-warnings",
            "--no-step-log",
            "--time-to-teleport", "-1",
            "--seed", str(42 + episode)  # Different seed per episode
        ]
        
        traci.start(sumo_cmd)
        
        try:
            # Get traffic lights
            tls_ids = traci.trafficlight.getIDList()
            
            # Get all controlled lanes
            all_lanes = []
            for tls_id in tls_ids:
                lanes = traci.trafficlight.getControlledLanes(tls_id)
                all_lanes.extend([l for l in lanes if not l.startswith(':')])
            all_lanes = list(set(all_lanes))
            
            # Reset controller
            controller.reset(tls_ids)
            
            # Initialize metrics collector
            metrics = MetricsCollector(all_lanes)
            
            step = 0
            max_steps = 3600  # 1 hour simulation
            
            while step < max_steps and traci.simulation.getMinExpectedNumber() > 0:
                # Get actions from controller
                for tls_id in tls_ids:
                    action = controller.get_action(tls_id)
                    traci.trafficlight.setPhase(tls_id, action)
                
                # Step simulation
                traci.simulationStep()
                
                # Collect metrics every 5 seconds
                if step % 5 == 0:
                    metrics.collect_step(reward_calculator)
                
                step += 1
            
            # Get episode summary
            summary = metrics.get_episode_summary()
            all_episode_results.append(summary)
            
            print(f"  Avg Waiting Time: {summary['avg_waiting_time']:.2f}s")
            print(f"  Avg Queue Length: {summary['avg_queue_length']:.2f}")
            print(f"  Total Reward: {summary['total_reward']:.2f}")
            
        finally:
            traci.close()
    
    # Compute statistics across episodes
    results = {
        'controller': controller_name,
        'num_episodes': num_episodes,
        'mean_waiting_time': np.mean([r['avg_waiting_time'] for r in all_episode_results]),
        'std_waiting_time': np.std([r['avg_waiting_time'] for r in all_episode_results]),
        'mean_queue_length': np.mean([r['avg_queue_length'] for r in all_episode_results]),
        'std_queue_length': np.std([r['avg_queue_length'] for r in all_episode_results]),
        'mean_throughput': np.mean([r['total_throughput'] for r in all_episode_results]),
        'std_throughput': np.std([r['total_throughput'] for r in all_episode_results]),
        'mean_reward': np.mean([r['total_reward'] for r in all_episode_results]),
        'std_reward': np.std([r['total_reward'] for r in all_episode_results]),
        'all_episodes': all_episode_results
    }
    
    return results

# =============================================================================
# SAVE RESULTS
# =============================================================================

def save_results(fixed_time_results, vac_results):
    """Save baseline results"""
    
    results_dir = Path("results/checkpoints/checkpoint_4")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Save detailed results
    all_results = {
        'checkpoint': 4,
        'frozen_sar': True,
        'baselines': {
            'fixed_time': fixed_time_results,
            'vac': vac_results
        }
    }
    
    results_file = results_dir / "baseline_results.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2)
    
    print_status(f"Saved results: {results_file}", "success")
    
    # Create summary table
    summary_file = results_dir / "baseline_summary.txt"
    
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("BASELINE CONTROLLERS PERFORMANCE SUMMARY\n")
        f.write("="*70 + "\n\n")
        
        f.write(f"Fixed-Time Controller:\n")
        f.write(f"  Avg Waiting Time: {fixed_time_results['mean_waiting_time']:.2f} ± {fixed_time_results['std_waiting_time']:.2f}s\n")
        f.write(f"  Avg Queue Length: {fixed_time_results['mean_queue_length']:.2f} ± {fixed_time_results['std_queue_length']:.2f}\n")
        f.write(f"  Avg Reward: {fixed_time_results['mean_reward']:.2f} ± {fixed_time_results['std_reward']:.2f}\n\n")
        
        f.write(f"Vehicle Actuated Control (VAC):\n")
        f.write(f"  Avg Waiting Time: {vac_results['mean_waiting_time']:.2f} ± {vac_results['std_waiting_time']:.2f}s\n")
        f.write(f"  Avg Queue Length: {vac_results['mean_queue_length']:.2f} ± {vac_results['std_queue_length']:.2f}\n")
        f.write(f"  Avg Reward: {vac_results['mean_reward']:.2f} ± {vac_results['std_reward']:.2f}\n\n")
        
        # Comparison
        wait_improvement = ((fixed_time_results['mean_waiting_time'] - vac_results['mean_waiting_time']) 
                           / fixed_time_results['mean_waiting_time'] * 100)
        
        f.write(f"VAC Improvement over Fixed-Time:\n")
        f.write(f"  Waiting Time: {wait_improvement:+.1f}%\n")
    
    print_status(f"Saved summary: {summary_file}", "success")
    
    return results_file, summary_file

# =============================================================================
# UPDATE CHECKPOINT STATUS
# =============================================================================

def update_checkpoint_status(fixed_time_results, vac_results):
    """Mark Checkpoint 4 as complete"""
    
    try:
        config_file = Path("config/project_config.json")
        
        if config_file.exists():
            with open(config_file, 'r', encoding='utf-8') as f:
                config = json.load(f)
        else:
            config = {"checkpoints": {}}
        
        if "4" not in config["checkpoints"]:
            config["checkpoints"]["4"] = {}
        
        config["checkpoints"]["4"]["status"] = "complete"
        config["checkpoints"]["4"]["completed_date"] = "2026-02-16"
        config["checkpoints"]["4"]["baselines_tested"] = ["fixed_time", "vac"]
        config["checkpoints"]["4"]["fixed_time_waiting"] = fixed_time_results['mean_waiting_time']
        config["checkpoints"]["4"]["vac_waiting"] = vac_results['mean_waiting_time']
        
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2)
        
        print_status("Checkpoint 4 marked complete", "success")
        return True
    
    except Exception as e:
        print_status(f"Could not update status: {e}", "warning")
        return False

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Execute baseline controller evaluation"""
    
    print("\n" + "="*70)
    print("CHECKPOINT 4: BASELINE CONTROLLERS")
    print("="*70)
    print(f"{Colors.YELLOW}Using FROZEN reward function from Checkpoint 3{Colors.END}")
    print("="*70)
    
    try:
        # Load SAR config
        sar_config = load_sar_config()
        
        print("\n📋 Controllers to Evaluate:")
        print("  1. Fixed-Time (cyclic phases)")
        print("  2. Vehicle Actuated Control (VAC)")
        
        # Create controllers
        print(f"\n{Colors.BLUE}Creating Controllers...{Colors.END}")
        fixed_time = FixedTimeController(sar_config)
        vac = VACController(sar_config)
        
        # Evaluate Fixed-Time
        fixed_time_results = run_baseline_evaluation(
            fixed_time, "Fixed-Time", num_episodes=5
        )
        
        if fixed_time_results is None:
            return 1
        
        # Evaluate VAC
        vac_results = run_baseline_evaluation(
            vac, "VAC", num_episodes=5
        )
        
        if vac_results is None:
            return 1
        
        # Save results
        print(f"\n{Colors.GREEN}{'='*70}{Colors.END}")
        print(f"{Colors.GREEN}SAVING RESULTS{Colors.END}")
        print(f"{Colors.GREEN}{'='*70}{Colors.END}\n")
        
        results_file, summary_file = save_results(fixed_time_results, vac_results)
        
        # Update checkpoint
        update_checkpoint_status(fixed_time_results, vac_results)
        
        # Display summary
        print("\n" + "="*70)
        print(f"{Colors.GREEN}✅ CHECKPOINT 4 COMPLETE!{Colors.END}")
        print("="*70)
        
        print("\n📊 Performance Summary:")
        print(f"\n  Fixed-Time:")
        print(f"    Waiting: {fixed_time_results['mean_waiting_time']:.2f} ± {fixed_time_results['std_waiting_time']:.2f}s")
        print(f"    Queue: {fixed_time_results['mean_queue_length']:.2f} ± {fixed_time_results['std_queue_length']:.2f}")
        
        print(f"\n  VAC:")
        print(f"    Waiting: {vac_results['mean_waiting_time']:.2f} ± {vac_results['std_waiting_time']:.2f}s")
        print(f"    Queue: {vac_results['mean_queue_length']:.2f} ± {vac_results['std_queue_length']:.2f}")
        
        improvement = ((fixed_time_results['mean_waiting_time'] - vac_results['mean_waiting_time']) 
                      / fixed_time_results['mean_waiting_time'] * 100)
        
        print(f"\n  VAC vs Fixed-Time: {improvement:+.1f}% waiting time")
        
        print("\n📁 Files Created:")
        print(f"  {results_file}")
        print(f"  {summary_file}")
        
        print(f"\n{Colors.YELLOW}📝 For Your Paper:{Colors.END}")
        print("  These baseline results will be compared against MA2C in Checkpoint 7")
        print("  Expected MA2C improvement: 15-30% over these baselines")
        
        print("\n🎯 Next: Checkpoint 5 - MA2C Architecture")
        print("  python experiments/checkpoint_5/checkpoint_5_architecture.py")
        
        return 0
    
    except KeyboardInterrupt:
        print("\n\nEvaluation interrupted by user")
        return 1
    
    except Exception as e:
        print("\n" + "="*70)
        print("❌ CHECKPOINT 4 FAILED")
        print("="*70)
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())