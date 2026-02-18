"""
Checkpoint 7: Evaluation & Comparison
Purpose: Evaluate trained MA2C and compare against baselines
Paper Section: Results & Analysis

Run: python experiments/checkpoint_7/checkpoint_7_evaluation.py
"""

import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch

try:
    import traci
except ImportError:
    print("⚠️  TraCI not found!")
    sys.exit(1)

# Colors
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    MAGENTA = '\033[95m'
    END = '\033[0m'

def print_status(message, status="info"):
    if status == "success":
        print(f"{Colors.GREEN}✓ {message}{Colors.END}")
    elif status == "error":
        print(f"{Colors.RED}✗ {message}{Colors.END}")
    elif status == "warning":
        print(f"{Colors.YELLOW}⚠ {message}{Colors.END}")
    else:
        print(f"{Colors.BLUE}ℹ {message}{Colors.END}")

# Import architecture (same as checkpoint 6)
import torch.nn as nn
import torch.nn.functional as F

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
    
    def get_action(self, state, deterministic=True):  # Deterministic for evaluation
        with torch.no_grad():
            if len(state.shape) == 1:
                state = state.unsqueeze(0)
            probs = self.forward(state)
            action = torch.argmax(probs, dim=-1)
            return action.item() if action.numel() == 1 else action

class SharedCritic(nn.Module):
    def __init__(self, state_dim, hidden_dims=[128, 128]):
        super().__init__()
        layers = []
        prev_dim = state_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        self.feature_layers = nn.Sequential(*layers)
        self.value_head = nn.Linear(prev_dim, 1)
    
    def forward(self, state):
        features = self.feature_layers(state)
        return self.value_head(features)

def extract_lane_state(lane_id, current_phase, time_since_green):
    """Extract 8D state"""
    queue = min(traci.lane.getLastStepHaltingNumber(lane_id) / 50.0, 1.0)
    waiting = min(traci.lane.getWaitingTime(lane_id) / 300.0, 1.0)
    occupancy = traci.lane.getLastStepOccupancy(lane_id) / 100.0
    time_norm = min(time_since_green / 120.0, 1.0)
    phase_one_hot = np.zeros(4)
    phase_one_hot[current_phase] = 1.0
    return np.array([queue, waiting, occupancy, time_norm, *phase_one_hot], dtype=np.float32)

def calculate_reward(lane_ids):
    """Calculate reward"""
    total_waiting = sum(traci.lane.getWaitingTime(lid) for lid in lane_ids)
    total_queue = sum(traci.lane.getLastStepHaltingNumber(lid) for lid in lane_ids)
    return -(1.0 * total_waiting + 0.5 * total_queue)

# =============================================================================
# EVALUATE MA2C
# =============================================================================

def evaluate_ma2c(actor, device, num_episodes=10):
    """Evaluate trained MA2C model"""
    
    print(f"\n{Colors.CYAN}{'='*70}{Colors.END}")
    print(f"{Colors.CYAN}EVALUATING MA2C{Colors.END}")
    print(f"{Colors.CYAN}{'='*70}{Colors.END}\n")
    
    sumo_config = "data/networks/grid_2x2/scenario.sumocfg"
    
    all_results = []
    
    for episode in range(num_episodes):
        print(f"Episode {episode + 1}/{num_episodes}...")
        
        sumo_cmd = [
            "sumo", "-c", sumo_config,
            "--no-warnings", "--no-step-log",
            "--time-to-teleport", "-1",
            "--seed", str(1000 + episode)  # Different seeds from training
        ]
        
        traci.start(sumo_cmd)
        
        try:
            tls_ids = traci.trafficlight.getIDList()
            all_lanes = []
            for tls_id in tls_ids:
                lanes = traci.trafficlight.getControlledLanes(tls_id)
                all_lanes.extend([l for l in lanes if not l.startswith(':')])
            all_lanes = list(set(all_lanes))
            
            phase_timers = {tls_id: 0 for tls_id in tls_ids}
            current_phases = {tls_id: 0 for tls_id in tls_ids}
            
            total_waiting = 0
            total_queue = 0
            total_reward = 0
            steps = 0
            max_steps = 720
            
            while steps < max_steps and traci.simulation.getMinExpectedNumber() > 0:
                if steps % 5 == 0:
                    # Get states and actions
                    actions = {}
                    for lane_id in all_lanes:
                        tls_id = [tid for tid in tls_ids if lane_id in traci.trafficlight.getControlledLanes(tid)][0]
                        state = extract_lane_state(lane_id, current_phases[tls_id], phase_timers[tls_id])
                        state_tensor = torch.FloatTensor(state).to(device)
                        action = actor.get_action(state_tensor, deterministic=True)
                        actions[lane_id] = action
                    
                    # Execute actions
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
                    
                    # Collect metrics
                    total_waiting += sum(traci.lane.getWaitingTime(l) for l in all_lanes)
                    total_queue += sum(traci.lane.getLastStepHaltingNumber(l) for l in all_lanes)
                    total_reward += calculate_reward(all_lanes)
                
                traci.simulationStep()
                for tls_id in tls_ids:
                    phase_timers[tls_id] += 1
                steps += 1
            
            result = {
                'avg_waiting_time': total_waiting / (steps // 5),
                'avg_queue_length': total_queue / (steps // 5),
                'total_reward': total_reward
            }
            all_results.append(result)
            
            print(f"  Waiting: {result['avg_waiting_time']:.2f}s, Queue: {result['avg_queue_length']:.2f}")
        
        finally:
            traci.close()
    
    # Compute statistics
    ma2c_results = {
        'controller': 'MA2C',
        'num_episodes': num_episodes,
        'mean_waiting_time': np.mean([r['avg_waiting_time'] for r in all_results]),
        'std_waiting_time': np.std([r['avg_waiting_time'] for r in all_results]),
        'mean_queue_length': np.mean([r['avg_queue_length'] for r in all_results]),
        'std_queue_length': np.std([r['avg_queue_length'] for r in all_results]),
        'mean_reward': np.mean([r['total_reward'] for r in all_results]),
        'std_reward': np.std([r['total_reward'] for r in all_results]),
        'all_episodes': all_results
    }
    
    print(f"\n  Mean: {ma2c_results['mean_waiting_time']:.2f} ± {ma2c_results['std_waiting_time']:.2f}s")
    
    return ma2c_results

# =============================================================================
# COMPARISON & VISUALIZATION
# =============================================================================

def create_comparison_plots(baseline_results, ma2c_results):
    """Create comparison plots for paper"""
    
    print(f"\n{Colors.BLUE}{'='*70}{Colors.END}")
    print(f"{Colors.BLUE}GENERATING PLOTS{Colors.END}")
    print(f"{Colors.BLUE}{'='*70}{Colors.END}\n")
    
    results_dir = Path("results/checkpoints/checkpoint_7")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract data
    fixed_time = baseline_results['fixed_time']
    vac = baseline_results['vac']
    
    methods = ['Fixed-Time', 'VAC', 'MA2C']
    waiting_means = [
        fixed_time['mean_waiting_time'],
        vac['mean_waiting_time'],
        ma2c_results['mean_waiting_time']
    ]
    waiting_stds = [
        fixed_time['std_waiting_time'],
        vac['std_waiting_time'],
        ma2c_results['std_waiting_time']
    ]
    
    queue_means = [
        fixed_time['mean_queue_length'],
        vac['mean_queue_length'],
        ma2c_results['mean_queue_length']
    ]
    queue_stds = [
        fixed_time['std_queue_length'],
        vac['std_queue_length'],
        ma2c_results['std_queue_length']
    ]
    
    # Plot 1: Waiting Time Comparison
    plt.figure(figsize=(10, 6))
    colors = ['#e74c3c', '#f39c12', '#27ae60']
    bars = plt.bar(methods, waiting_means, yerr=waiting_stds, capsize=5, color=colors, alpha=0.8)
    plt.ylabel('Average Waiting Time (seconds)', fontsize=12)
    plt.title('Traffic Signal Control Performance Comparison', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, mean, std in zip(bars, waiting_means, waiting_stds):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{mean:.1f}±{std:.1f}s',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(results_dir / 'waiting_time_comparison.png', dpi=300, bbox_inches='tight')
    print_status(f"Saved: waiting_time_comparison.png", "success")
    plt.close()
    
    # Plot 2: Queue Length Comparison
    plt.figure(figsize=(10, 6))
    bars = plt.bar(methods, queue_means, yerr=queue_stds, capsize=5, color=colors, alpha=0.8)
    plt.ylabel('Average Queue Length (vehicles)', fontsize=12)
    plt.title('Queue Length Comparison', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    
    for bar, mean, std in zip(bars, queue_means, queue_stds):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{mean:.1f}±{std:.1f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(results_dir / 'queue_length_comparison.png', dpi=300, bbox_inches='tight')
    print_status(f"Saved: queue_length_comparison.png", "success")
    plt.close()
    
    # Plot 3: Improvement Percentages
    fixed_wait = fixed_time['mean_waiting_time']
    improvements = [
        0,  # Fixed-time baseline
        ((fixed_wait - vac['mean_waiting_time']) / fixed_wait) * 100,
        ((fixed_wait - ma2c_results['mean_waiting_time']) / fixed_wait) * 100
    ]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(methods, improvements, color=colors, alpha=0.8)
    plt.ylabel('Improvement over Fixed-Time (%)', fontsize=12)
    plt.title('Performance Improvement Comparison', fontsize=14, fontweight='bold')
    plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    plt.grid(axis='y', alpha=0.3)
    
    for bar, imp in zip(bars, improvements):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{imp:.1f}%',
                ha='center', va='bottom' if imp > 0 else 'top',
                fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(results_dir / 'improvement_comparison.png', dpi=300, bbox_inches='tight')
    print_status(f"Saved: improvement_comparison.png", "success")
    plt.close()
    
    return results_dir

# =============================================================================
# STATISTICAL ANALYSIS
# =============================================================================

def perform_statistical_analysis(baseline_results, ma2c_results):
    """Perform statistical significance tests"""
    
    print(f"\n{Colors.MAGENTA}{'='*70}{Colors.END}")
    print(f"{Colors.MAGENTA}STATISTICAL ANALYSIS{Colors.END}")
    print(f"{Colors.MAGENTA}{'='*70}{Colors.END}\n")
    
    from scipy import stats
    
    fixed_time = baseline_results['fixed_time']
    vac = baseline_results['vac']
    
    # Get all episode waiting times
    fixed_waiting = [ep['avg_waiting_time'] for ep in fixed_time['all_episodes']]
    vac_waiting = [ep['avg_waiting_time'] for ep in vac['all_episodes']]
    ma2c_waiting = [ep['avg_waiting_time'] for ep in ma2c_results['all_episodes']]
    
    # T-tests
    _, p_ma2c_vs_fixed = stats.ttest_ind(ma2c_waiting, fixed_waiting)
    _, p_ma2c_vs_vac = stats.ttest_ind(ma2c_waiting, vac_waiting)
    
    print(f"MA2C vs Fixed-Time:")
    print(f"  p-value: {p_ma2c_vs_fixed:.4f}")
    print(f"  Significant: {'YES ✓' if p_ma2c_vs_fixed < 0.05 else 'NO ✗'}")
    
    print(f"\nMA2C vs VAC:")
    print(f"  p-value: {p_ma2c_vs_vac:.4f}")
    print(f"  Significant: {'YES ✓' if p_ma2c_vs_vac < 0.05 else 'NO ✗'}")
    
    return {
        'p_ma2c_vs_fixed': p_ma2c_vs_fixed,
        'p_ma2c_vs_vac': p_ma2c_vs_vac
    }

# =============================================================================
# GENERATE PAPER TABLE
# =============================================================================

def generate_paper_table(baseline_results, ma2c_results, stats):
    """Generate LaTeX table for paper"""
    
    fixed_time = baseline_results['fixed_time']
    vac = baseline_results['vac']
    
    # Calculate improvements
    fixed_wait = fixed_time['mean_waiting_time']
    vac_improvement = ((fixed_wait - vac['mean_waiting_time']) / fixed_wait) * 100
    ma2c_improvement = ((fixed_wait - ma2c_results['mean_waiting_time']) / fixed_wait) * 100
    
    latex_table = r"""\begin{table}[h]
\centering
\caption{Performance Comparison of Traffic Signal Control Methods}
\label{tab:performance_comparison}
\begin{tabular}{lccc}
\hline
\textbf{Method} & \textbf{Avg Waiting (s)} & \textbf{Avg Queue} & \textbf{Improvement} \\
\hline
Fixed-Time & """ + f"{fixed_time['mean_waiting_time']:.2f} $\\pm$ {fixed_time['std_waiting_time']:.2f}" + r""" & """ + f"{fixed_time['mean_queue_length']:.2f} $\\pm$ {fixed_time['std_queue_length']:.2f}" + r""" & Baseline \\
VAC & """ + f"{vac['mean_waiting_time']:.2f} $\\pm$ {vac['std_waiting_time']:.2f}" + r""" & """ + f"{vac['mean_queue_length']:.2f} $\\pm$ {vac['std_queue_length']:.2f}" + r""" & """ + f"{vac_improvement:.1f}\\%" + r""" \\
MA2C (Ours) & """ + f"{ma2c_results['mean_waiting_time']:.2f} $\\pm$ {ma2c_results['std_waiting_time']:.2f}" + r""" & """ + f"{ma2c_results['mean_queue_length']:.2f} $\\pm$ {ma2c_results['std_queue_length']:.2f}" + r""" & """ + f"{ma2c_improvement:.1f}\\%" + r""" \\
\hline
\end{tabular}
\end{table}
"""
    
    results_dir = Path("results/checkpoints/checkpoint_7")
    table_file = results_dir / "results_table.tex"
    table_file.write_text(latex_table, encoding='utf-8')
    
    print_status(f"Saved: results_table.tex", "success")
    
    return latex_table

# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n" + "="*70)
    print("CHECKPOINT 7: EVALUATION & COMPARISON")
    print("="*70)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Load SAR config
    sar_file = Path("config/sar_config_FROZEN.json")
    with open(sar_file) as f:
        sar_config = json.load(f)
    
    state_dim = sar_config['state_space']['dimension']
    action_dim = sar_config['action_space']['num_actions']
    
    # Load trained model
    print(f"\n📥 Loading trained MA2C model...")
    model_path = Path("results/checkpoints/checkpoint_6/best_model.pt")
    
    if not model_path.exists():
        print_status("Trained model not found! Run Checkpoint 6 first.", "error")
        return 1
    
    checkpoint = torch.load(model_path, map_location=device)
    
    actor = SharedActor(state_dim, action_dim).to(device)
    actor.load_state_dict(checkpoint['actor'])
    actor.eval()
    
    print_status(f"Loaded model from episode {checkpoint.get('episode', '?')}", "success")
    
    # Load baseline results
    print(f"\n📥 Loading baseline results...")
    baseline_path = Path("results/checkpoints/checkpoint_4/baseline_results.json")
    
    if not baseline_path.exists():
        print_status("Baseline results not found! Run Checkpoint 4 first.", "error")
        return 1
    
    with open(baseline_path) as f:
        baseline_data = json.load(f)
        baseline_results = baseline_data['baselines']
    
    print_status("Loaded baseline results", "success")
    
    # Evaluate MA2C
    ma2c_results = evaluate_ma2c(actor, device, num_episodes=10)
    
    # Create comparison plots
    results_dir = create_comparison_plots(baseline_results, ma2c_results)
    
    # Statistical analysis
    try:
        stats = perform_statistical_analysis(baseline_results, ma2c_results)
    except ImportError:
        print_status("scipy not available, skipping statistical tests", "warning")
        stats = {}
    
    # Generate paper table
    print(f"\n{Colors.GREEN}{'='*70}{Colors.END}")
    print(f"{Colors.GREEN}GENERATING PAPER MATERIALS{Colors.END}")
    print(f"{Colors.GREEN}{'='*70}{Colors.END}\n")
    
    latex_table = generate_paper_table(baseline_results, ma2c_results, stats)
    
    # Save all results
    final_results = {
        'baselines': baseline_results,
        'ma2c': ma2c_results,
        'statistics': stats
    }
    
    with open(results_dir / "final_comparison.json", 'w') as f:
        json.dump(final_results, f, indent=2)
    
    print_status("Saved: final_comparison.json", "success")
    
    # Summary
    print("\n" + "="*70)
    print(f"{Colors.GREEN}✅ CHECKPOINT 7 COMPLETE!{Colors.END}")
    print("="*70)
    
    print(f"\n📊 FINAL RESULTS:")
    print(f"\n  Fixed-Time: {baseline_results['fixed_time']['mean_waiting_time']:.2f} ± {baseline_results['fixed_time']['std_waiting_time']:.2f}s")
    print(f"  VAC:        {baseline_results['vac']['mean_waiting_time']:.2f} ± {baseline_results['vac']['std_waiting_time']:.2f}s")
    print(f"  MA2C:       {ma2c_results['mean_waiting_time']:.2f} ± {ma2c_results['std_waiting_time']:.2f}s")
    
    fixed_wait = baseline_results['fixed_time']['mean_waiting_time']
    vac_wait = baseline_results['vac']['mean_waiting_time']
    ma2c_wait = ma2c_results['mean_waiting_time']
    
    print(f"\n📈 IMPROVEMENTS:")
    print(f"  MA2C vs Fixed-Time: {((fixed_wait - ma2c_wait) / fixed_wait * 100):+.1f}%")
    print(f"  MA2C vs VAC:        {((vac_wait - ma2c_wait) / vac_wait * 100):+.1f}%")
    
    print(f"\n📁 FILES CREATED:")
    print(f"  {results_dir / 'waiting_time_comparison.png'}")
    print(f"  {results_dir / 'queue_length_comparison.png'}")
    print(f"  {results_dir / 'improvement_comparison.png'}")
    print(f"  {results_dir / 'results_table.tex'}")
    print(f"  {results_dir / 'final_comparison.json'}")
    
    print(f"\n🎓 FOR YOUR PAPER:")
    print(f"  1. Use the 3 PNG files as figures")
    print(f"  2. Copy results_table.tex into your paper")
    print(f"  3. Your MA2C results are ready!")
    
    print(f"\n🎯 Next: Checkpoints 8-9 (Optional refinements)")
    
    return 0

if __name__ == "__main__":
    try:
        import scipy
    except ImportError:
        print("⚠️  Installing scipy for statistical tests...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "scipy"])
    
    sys.exit(main())