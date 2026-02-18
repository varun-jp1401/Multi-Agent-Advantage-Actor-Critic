"""
Checkpoint 3: Freeze State/Action/Reward (SAR)
Purpose: Define and lock the state space, action space, and reward function
Paper Section: Methodology - Problem Formulation

⚠️ CRITICAL: These definitions will be used throughout ALL remaining checkpoints.
             NO CHANGES allowed after this checkpoint!

Run: python experiments/checkpoint_3/checkpoint_3_freeze_sar.py
"""

import json
import yaml
from pathlib import Path
import numpy as np
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# Colors for output
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    MAGENTA = '\033[95m'
    END = '\033[0m'

def print_status(message, status="info"):
    """Print colored status"""
    if status == "success":
        print(f"{Colors.GREEN}✓ {message}{Colors.END}")
    elif status == "error":
        print(f"{Colors.RED}✗ {message}{Colors.END}")
    elif status == "warning":
        print(f"{Colors.YELLOW}⚠ {message}{Colors.END}")
    elif status == "header":
        print(f"{Colors.CYAN}{message}{Colors.END}")
    else:
        print(f"{Colors.BLUE}ℹ {message}{Colors.END}")

# =============================================================================
# STATE SPACE DEFINITION (FROZEN)
# =============================================================================

STATE_SPACE = {
    "description": "Per-lane state observation for MA2C agents",
    "type": "continuous",
    "features": [
        {
            "name": "queue_length",
            "description": "Number of vehicles halting/queuing on the lane",
            "unit": "vehicles",
            "range": [0, 50],  # Assume max 50 vehicles can queue
            "normalization": "min-max",
            "normalized_range": [0.0, 1.0]
        },
        {
            "name": "waiting_time",
            "description": "Cumulative waiting time of all vehicles on lane",
            "unit": "seconds",
            "range": [0, 300],  # Max 5 minutes
            "normalization": "min-max",
            "normalized_range": [0.0, 1.0]
        },
        {
            "name": "occupancy",
            "description": "Percentage of lane occupied by vehicles",
            "unit": "percentage",
            "range": [0, 100],
            "normalization": "divide-by-100",
            "normalized_range": [0.0, 1.0]
        },
        {
            "name": "time_since_last_green",
            "description": "Time elapsed since this lane had green light",
            "unit": "seconds",
            "range": [0, 120],  # Max 2 minutes
            "normalization": "min-max",
            "normalized_range": [0.0, 1.0]
        },
        {
            "name": "current_phase",
            "description": "One-hot encoding of current signal phase",
            "unit": "categorical",
            "encoding": "one-hot",
            "num_phases": 4,
            "phase_mapping": {
                0: "NS_Green",
                1: "NS_Yellow",
                2: "EW_Green",
                3: "EW_Yellow"
            }
        }
    ],
    "dimension": 8,  # 4 continuous + 4 one-hot
    "calculation": "queue(1) + waiting(1) + occupancy(1) + time_since_green(1) + phase_one_hot(4) = 8"
}

# =============================================================================
# ACTION SPACE DEFINITION (FROZEN)
# =============================================================================

ACTION_SPACE = {
    "description": "Discrete phase selection for traffic signal control",
    "type": "discrete",
    "num_actions": 4,
    "actions": [
        {
            "id": 0,
            "name": "NS_Green",
            "description": "North-South green, East-West red",
            "phase_index": 0,
            "state_pattern": "rrGGrrGG",
            "typical_duration": 30
        },
        {
            "id": 1,
            "name": "NS_Yellow",
            "description": "North-South yellow transition",
            "phase_index": 1,
            "state_pattern": "rryyrryy",
            "typical_duration": 3
        },
        {
            "id": 2,
            "name": "EW_Green",
            "description": "East-West green, North-South red",
            "phase_index": 2,
            "state_pattern": "GGrrGGrr",
            "typical_duration": 30
        },
        {
            "id": 3,
            "name": "EW_Yellow",
            "description": "East-West yellow transition",
            "phase_index": 3,
            "state_pattern": "yyrryyrr",
            "typical_duration": 3
        }
    ],
    "constraints": {
        "min_green_time": 10,  # Minimum green duration (seconds)
        "max_green_time": 60,  # Maximum green duration (seconds)
        "yellow_time": 3,       # Fixed yellow duration (seconds)
        "all_red_time": 0       # No all-red phase
    },
    "action_selection_strategy": "policy_based",
    "notes": "Agents select target phase; system handles yellow transitions"
}

# =============================================================================
# REWARD FUNCTION DEFINITION (FROZEN)
# =============================================================================

REWARD_FUNCTION = {
    "description": "Weighted negative reward penalizing congestion",
    "type": "immediate_reward",
    "formula": "r_t = -(α × Δwaiting_time + β × Δqueue_length)",
    "components": [
        {
            "name": "waiting_time_penalty",
            "description": "Change in total waiting time",
            "symbol": "Δwaiting_time",
            "weight": "α",
            "weight_value": 1.0,
            "unit": "seconds",
            "calculation": "sum of waiting times across all lanes"
        },
        {
            "name": "queue_length_penalty",
            "description": "Change in total queue length",
            "symbol": "Δqueue_length",
            "weight": "β",
            "weight_value": 0.5,
            "unit": "vehicles",
            "calculation": "sum of halting vehicles across all lanes"
        }
    ],
    "mathematical_form": "r_t = -(1.0 × waiting_time + 0.5 × queue_length)",
    "optimization_goal": "maximize",
    "expected_range": [-1000, 0],  # Negative rewards
    "normalization": "none",
    "notes": [
        "Negative reward encourages minimizing congestion",
        "Waiting time weighted higher than queue length",
        "Reward computed per step (every 5 seconds)",
        "Individual lane rewards summed for global performance"
    ]
}

# =============================================================================
# MDP FORMULATION (FROZEN)
# =============================================================================

MDP_FORMULATION = {
    "name": "Multi-Agent Traffic Signal Control MDP",
    "description": "Markov Decision Process formulation for MA2C",
    
    "state_space": {
        "S": "Cartesian product of all lane states",
        "dimension_per_agent": STATE_SPACE["dimension"],
        "total_agents": 16,  # From Checkpoint 2
        "global_state_dim": STATE_SPACE["dimension"] * 16
    },
    
    "action_space": {
        "A": "Discrete phase selection per intersection",
        "dimension_per_agent": ACTION_SPACE["num_actions"],
        "total_agents": 16,
        "note": "Lane agents share actions at intersection level"
    },
    
    "transition_function": {
        "T": "s_{t+1} = T(s_t, a_t)",
        "description": "SUMO traffic simulator dynamics",
        "stochastic": True,
        "deterministic_component": "traffic flow physics",
        "stochastic_component": "vehicle arrival randomness"
    },
    
    "reward_function": {
        "R": "R(s_t, a_t) → r_t",
        "structure": "immediate reward",
        "scope": "per-lane, aggregated globally"
    },
    
    "discount_factor": {
        "γ": 0.99,
        "description": "Standard RL discount factor",
        "justification": "Long-term planning with slight preference for immediate rewards"
    },
    
    "time_step": {
        "Δt": 5,
        "unit": "seconds",
        "description": "Decision interval for MA2C agents"
    },
    
    "episode_length": {
        "T_max": 3600,
        "unit": "seconds",
        "description": "1 hour simulation episodes"
    }
}

# =============================================================================
# STEP 1: Display SAR Definitions
# =============================================================================

def display_sar_definitions():
    """Display comprehensive SAR definitions"""
    
    print("\n" + "="*70)
    print("STATE / ACTION / REWARD DEFINITIONS")
    print("="*70)
    
    # State Space
    print(f"\n{Colors.CYAN}{'='*70}{Colors.END}")
    print(f"{Colors.CYAN}STATE SPACE{Colors.END}")
    print(f"{Colors.CYAN}{'='*70}{Colors.END}")
    
    print(f"\n📊 State Dimension: {STATE_SPACE['dimension']}")
    print(f"📊 Per-Lane Observation Vector: s ∈ ℝ^{STATE_SPACE['dimension']}")
    
    print("\n🔍 Features:")
    for i, feature in enumerate(STATE_SPACE['features'], 1):
        print(f"\n  {i}. {feature['name'].upper()}")
        print(f"     Description: {feature['description']}")
        if 'range' in feature:
            print(f"     Range: {feature['range']} {feature['unit']}")
            print(f"     Normalized: {feature['normalized_range']}")
        elif 'num_phases' in feature:
            print(f"     Encoding: {feature['encoding']} ({feature['num_phases']} phases)")
    
    # Action Space
    print(f"\n{Colors.MAGENTA}{'='*70}{Colors.END}")
    print(f"{Colors.MAGENTA}ACTION SPACE{Colors.END}")
    print(f"{Colors.MAGENTA}{'='*70}{Colors.END}")
    
    print(f"\n🎮 Action Type: {ACTION_SPACE['type'].upper()}")
    print(f"🎮 Number of Actions: {ACTION_SPACE['num_actions']}")
    
    print("\n🚦 Available Actions:")
    for action in ACTION_SPACE['actions']:
        print(f"\n  {action['id']}. {action['name']}")
        print(f"     {action['description']}")
        print(f"     Phase pattern: {action['state_pattern']}")
        print(f"     Duration: {action['typical_duration']}s")
    
    print("\n⚠️  Constraints:")
    for key, value in ACTION_SPACE['constraints'].items():
        print(f"     {key}: {value}")
    
    # Reward Function
    print(f"\n{Colors.YELLOW}{'='*70}{Colors.END}")
    print(f"{Colors.YELLOW}REWARD FUNCTION{Colors.END}")
    print(f"{Colors.YELLOW}{'='*70}{Colors.END}")
    
    print(f"\n💰 Formula: {REWARD_FUNCTION['formula']}")
    print(f"💰 Expanded: {REWARD_FUNCTION['mathematical_form']}")
    
    print("\n📈 Components:")
    for comp in REWARD_FUNCTION['components']:
        print(f"\n  • {comp['name'].upper()}")
        print(f"    Weight ({comp['symbol']}): {comp['weight_value']}")
        print(f"    Calculation: {comp['calculation']}")
    
    print(f"\n🎯 Optimization Goal: {REWARD_FUNCTION['optimization_goal'].upper()}")
    print(f"🎯 Expected Range: {REWARD_FUNCTION['expected_range']}")
    
    # MDP Formulation
    print(f"\n{Colors.GREEN}{'='*70}{Colors.END}")
    print(f"{Colors.GREEN}MDP FORMULATION{Colors.END}")
    print(f"{Colors.GREEN}{'='*70}{Colors.END}")
    
    print(f"\n📐 State Space (S): Dimension = {MDP_FORMULATION['state_space']['global_state_dim']}")
    print(f"   {MDP_FORMULATION['state_space']['dimension_per_agent']} per agent × {MDP_FORMULATION['state_space']['total_agents']} agents")
    
    print(f"\n🎮 Action Space (A): {MDP_FORMULATION['action_space']['dimension_per_agent']} discrete actions")
    
    print(f"\n🔄 Transition (T): {MDP_FORMULATION['transition_function']['description']}")
    
    print(f"\n💎 Discount Factor (γ): {MDP_FORMULATION['discount_factor']['γ']}")
    
    print(f"\n⏱️  Time Step: {MDP_FORMULATION['time_step']['Δt']} seconds")
    print(f"⏱️  Episode Length: {MDP_FORMULATION['episode_length']['T_max']} seconds")

# =============================================================================
# STEP 2: Validate Definitions
# =============================================================================

def validate_definitions():
    """Validate all SAR definitions"""
    
    print(f"\n{Colors.CYAN}{'='*70}{Colors.END}")
    print(f"{Colors.CYAN}VALIDATION{Colors.END}")
    print(f"{Colors.CYAN}{'='*70}{Colors.END}\n")
    
    all_valid = True
    
    # Validate state dimension
    print("📊 Validating State Space...")
    calculated_dim = 0
    for feature in STATE_SPACE['features']:
        if 'num_phases' in feature:
            calculated_dim += feature['num_phases']
        else:
            calculated_dim += 1
    
    if calculated_dim == STATE_SPACE['dimension']:
        print_status(f"State dimension correct: {calculated_dim}", "success")
    else:
        print_status(f"State dimension mismatch! Expected {STATE_SPACE['dimension']}, got {calculated_dim}", "error")
        all_valid = False
    
    # Validate action space
    print("\n🎮 Validating Action Space...")
    if len(ACTION_SPACE['actions']) == ACTION_SPACE['num_actions']:
        print_status(f"Action count correct: {ACTION_SPACE['num_actions']}", "success")
    else:
        print_status("Action count mismatch!", "error")
        all_valid = False
    
    # Validate reward weights
    print("\n💰 Validating Reward Function...")
    weight_sum = sum(comp['weight_value'] for comp in REWARD_FUNCTION['components'])
    print_status(f"Total weight: {weight_sum}", "info")
    if weight_sum > 0:
        print_status("Weights are positive (expected for penalties)", "success")
    else:
        print_status("Warning: Unexpected weight configuration", "warning")
    
    # Validate MDP consistency
    print("\n📐 Validating MDP Formulation...")
    mdp_state_dim = MDP_FORMULATION['state_space']['dimension_per_agent']
    if mdp_state_dim == STATE_SPACE['dimension']:
        print_status("MDP state dimension consistent", "success")
    else:
        print_status("MDP state dimension inconsistent!", "error")
        all_valid = False
    
    mdp_action_dim = MDP_FORMULATION['action_space']['dimension_per_agent']
    if mdp_action_dim == ACTION_SPACE['num_actions']:
        print_status("MDP action dimension consistent", "success")
    else:
        print_status("MDP action dimension inconsistent!", "error")
        all_valid = False
    
    return all_valid

# =============================================================================
# STEP 3: Create Example State/Action/Reward
# =============================================================================

def create_example_sar():
    """Create example state, action, and reward"""
    
    print(f"\n{Colors.MAGENTA}{'='*70}{Colors.END}")
    print(f"{Colors.MAGENTA}EXAMPLE STATE / ACTION / REWARD{Colors.END}")
    print(f"{Colors.MAGENTA}{'='*70}{Colors.END}\n")
    
    # Example state
    example_state = np.array([
        0.6,   # queue_length (normalized: 30 vehicles out of 50)
        0.7,   # waiting_time (normalized: 210s out of 300s)
        0.5,   # occupancy (50%)
        0.4,   # time_since_last_green (48s out of 120s)
        0,     # phase one-hot: not phase 0
        0,     # phase one-hot: not phase 1
        1,     # phase one-hot: IS phase 2 (EW Green)
        0      # phase one-hot: not phase 3
    ])
    
    print("📊 Example State Vector:")
    print(f"   s = {example_state}")
    print(f"\n   Interpretation:")
    print(f"   • Queue: {example_state[0]:.2f} (normalized) → ~30 vehicles")
    print(f"   • Waiting: {example_state[1]:.2f} (normalized) → ~210 seconds")
    print(f"   • Occupancy: {example_state[2]:.2f} → 50%")
    print(f"   • Time since green: {example_state[3]:.2f} → ~48 seconds")
    print(f"   • Current phase: EW_Green (Phase 2)")
    
    # Example action
    example_action = 0  # Switch to NS Green
    
    print(f"\n🎮 Example Action:")
    print(f"   a = {example_action}")
    print(f"   Action name: {ACTION_SPACE['actions'][example_action]['name']}")
    print(f"   Description: {ACTION_SPACE['actions'][example_action]['description']}")
    
    # Example reward calculation
    waiting_time = 50.0  # seconds
    queue_length = 15.0  # vehicles
    
    alpha = REWARD_FUNCTION['components'][0]['weight_value']
    beta = REWARD_FUNCTION['components'][1]['weight_value']
    
    reward = -(alpha * waiting_time + beta * queue_length)
    
    print(f"\n💰 Example Reward Calculation:")
    print(f"   waiting_time = {waiting_time} seconds")
    print(f"   queue_length = {queue_length} vehicles")
    print(f"   α = {alpha}, β = {beta}")
    print(f"   r = -({alpha} × {waiting_time} + {beta} × {queue_length})")
    print(f"   r = {reward:.2f}")
    
    return example_state, example_action, reward

# =============================================================================
# STEP 4: Save SAR Configuration
# =============================================================================

def save_sar_config():
    """Save frozen SAR configuration"""
    
    print(f"\n{Colors.BLUE}{'='*70}{Colors.END}")
    print(f"{Colors.BLUE}SAVING CONFIGURATION{Colors.END}")
    print(f"{Colors.BLUE}{'='*70}{Colors.END}\n")
    
    # Create config directory
    config_dir = Path("config")
    config_dir.mkdir(exist_ok=True)
    
    # Complete SAR configuration
    sar_config = {
        "checkpoint": 3,
        "status": "FROZEN",
        "frozen_date": "2026-02-16",
        "state_space": STATE_SPACE,
        "action_space": ACTION_SPACE,
        "reward_function": REWARD_FUNCTION,
        "mdp_formulation": MDP_FORMULATION
    }
    
    # Save as JSON
    json_file = config_dir / "sar_config_FROZEN.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(sar_config, f, indent=2)
    print_status(f"Saved JSON: {json_file}", "success")
    
    # Save as YAML (for human readability)
    yaml_file = config_dir / "sar_config_FROZEN.yaml"
    with open(yaml_file, 'w', encoding='utf-8') as f:
        yaml.dump(sar_config, f, default_flow_style=False, sort_keys=False)
    print_status(f"Saved YAML: {yaml_file}", "success")
    
    return json_file, yaml_file

# =============================================================================
# STEP 5: Generate Paper Documentation
# =============================================================================

def generate_paper_documentation():
    """Generate LaTeX documentation for paper"""
    
    print(f"\n{Colors.GREEN}{'='*70}{Colors.END}")
    print(f"{Colors.GREEN}GENERATING PAPER DOCUMENTATION{Colors.END}")
    print(f"{Colors.GREEN}{'='*70}{Colors.END}\n")
    
    latex_doc = r"""% SAR Configuration for Paper
% Auto-generated from Checkpoint 3

\subsection{Problem Formulation}

We formulate traffic signal control as a Markov Decision Process (MDP) 
defined by the tuple $\langle \mathcal{S}, \mathcal{A}, \mathcal{T}, 
\mathcal{R}, \gamma \rangle$, where:

\subsubsection{State Space}

Each lane-level agent $i$ observes a state vector $s_i \in \mathbb{R}^8$ comprising:

\begin{equation}
s_i = [\text{queue}_i, \text{wait}_i, \text{occ}_i, \text{time}_i, \phi_i]
\end{equation}

where:
\begin{itemize}
    \item $\text{queue}_i \in [0,1]$: Normalized queue length (max 50 vehicles)
    \item $\text{wait}_i \in [0,1]$: Normalized cumulative waiting time (max 300s)
    \item $\text{occ}_i \in [0,1]$: Lane occupancy percentage
    \item $\text{time}_i \in [0,1]$: Normalized time since last green (max 120s)
    \item $\phi_i \in \{0,1\}^4$: One-hot encoding of current signal phase
\end{itemize}

The global state is $s = [s_1, s_2, \ldots, s_{16}] \in \mathbb{R}^{128}$ 
for our 16 lane agents.

\subsubsection{Action Space}

The action space $\mathcal{A} = \{0, 1, 2, 3\}$ represents discrete phase 
selection:

\begin{itemize}
    \item $a=0$: North-South green phase (30s nominal duration)
    \item $a=1$: North-South yellow transition (3s fixed)
    \item $a=2$: East-West green phase (30s nominal duration)
    \item $a=3$: East-West yellow transition (3s fixed)
\end{itemize}

Subject to constraints: $t_{\text{green}} \in [10, 60]$ seconds, 
$t_{\text{yellow}} = 3$ seconds.

\subsubsection{Reward Function}

The immediate reward at time $t$ penalizes congestion:

\begin{equation}
r_t = -\left(\alpha \sum_{i=1}^{N} w_i(t) + \beta \sum_{i=1}^{N} q_i(t)\right)
\end{equation}

where $w_i(t)$ is waiting time on lane $i$, $q_i(t)$ is queue length, 
$\alpha = 1.0$, $\beta = 0.5$, and $N=16$ lanes. The objective is to 
maximize cumulative discounted reward:

\begin{equation}
J = \mathbb{E}\left[\sum_{t=0}^{T} \gamma^t r_t\right], \quad \gamma = 0.99
\end{equation}

\subsubsection{Transition Dynamics}

State transitions $s_{t+1} = \mathcal{T}(s_t, a_t)$ are governed by SUMO 
traffic simulator physics, incorporating vehicle kinematics, driver behavior, 
and stochastic arrival processes. Actions are executed at 5-second intervals.
"""
    
    paper_dir = Path("paper")
    paper_dir.mkdir(exist_ok=True)
    
    latex_file = paper_dir / "sar_formulation.tex"
    latex_file.write_text(latex_doc, encoding='utf-8')
    
    print_status(f"LaTeX documentation: {latex_file}", "success")
    
    return latex_file

# =============================================================================
# STEP 6: Create Implementation Code Templates
# =============================================================================

def create_implementation_templates():
    """Create Python code templates for SAR"""
    
    print(f"\n{Colors.CYAN}{'='*70}{Colors.END}")
    print(f"{Colors.CYAN}CREATING IMPLEMENTATION TEMPLATES{Colors.END}")
    print(f"{Colors.CYAN}{'='*70}{Colors.END}\n")
    
    # State extraction template
    state_template = '''"""
State Extraction Module (AUTO-GENERATED FROM CHECKPOINT 3)
"""

import numpy as np
import traci

def extract_lane_state(lane_id, current_phase, time_since_last_green):
    """
    Extract state vector for a single lane
    
    Args:
        lane_id: SUMO lane identifier
        current_phase: Current traffic signal phase (0-3)
        time_since_last_green: Seconds since lane had green
    
    Returns:
        state: numpy array of shape (8,)
    """
    # Feature 1: Queue length (normalized)
    queue_length = traci.lane.getLastStepHaltingNumber(lane_id)
    queue_norm = min(queue_length / 50.0, 1.0)
    
    # Feature 2: Waiting time (normalized)
    waiting_time = traci.lane.getWaitingTime(lane_id)
    waiting_norm = min(waiting_time / 300.0, 1.0)
    
    # Feature 3: Occupancy (already in percentage)
    occupancy = traci.lane.getLastStepOccupancy(lane_id) / 100.0
    
    # Feature 4: Time since last green (normalized)
    time_norm = min(time_since_last_green / 120.0, 1.0)
    
    # Feature 5: Current phase (one-hot)
    phase_one_hot = np.zeros(4)
    phase_one_hot[current_phase] = 1.0
    
    # Combine all features
    state = np.array([
        queue_norm,
        waiting_norm,
        occupancy,
        time_norm,
        *phase_one_hot
    ], dtype=np.float32)
    
    return state


def extract_all_lane_states(lane_ids, traffic_light_states):
    """
    Extract states for all lanes
    
    Args:
        lane_ids: List of lane identifiers
        traffic_light_states: Dict mapping lane_id to (current_phase, time_since_green)
    
    Returns:
        states: Dict mapping lane_id to state vector
    """
    states = {}
    
    for lane_id in lane_ids:
        current_phase, time_since_green = traffic_light_states.get(
            lane_id, (0, 0)
        )
        states[lane_id] = extract_lane_state(
            lane_id, current_phase, time_since_green
        )
    
    return states
'''
    
    # Reward calculation template
    reward_template = '''"""
Reward Calculation Module (AUTO-GENERATED FROM CHECKPOINT 3)
"""

import traci

def calculate_lane_reward(lane_id):
    """
    Calculate reward for a single lane
    
    Args:
        lane_id: SUMO lane identifier
    
    Returns:
        reward: Scalar reward value (negative)
    """
    # Get metrics
    waiting_time = traci.lane.getWaitingTime(lane_id)
    queue_length = traci.lane.getLastStepHaltingNumber(lane_id)
    
    # Reward weights (from SAR config)
    alpha = 1.0  # waiting time weight
    beta = 0.5   # queue length weight
    
    # Calculate reward
    reward = -(alpha * waiting_time + beta * queue_length)
    
    return reward


def calculate_global_reward(lane_ids):
    """
    Calculate global reward across all lanes
    
    Args:
        lane_ids: List of all lane identifiers
    
    Returns:
        total_reward: Aggregated reward
        lane_rewards: Dict of individual lane rewards
    """
    lane_rewards = {}
    total_reward = 0.0
    
    for lane_id in lane_ids:
        reward = calculate_lane_reward(lane_id)
        lane_rewards[lane_id] = reward
        total_reward += reward
    
    return total_reward, lane_rewards
'''
    
    # Action execution template
    action_template = '''"""
Action Execution Module (AUTO-GENERATED FROM CHECKPOINT 3)
"""

import traci

# Action mapping (from SAR config)
ACTION_TO_PHASE = {
    0: 0,  # NS_Green
    1: 1,  # NS_Yellow
    2: 2,  # EW_Green
    3: 3   # EW_Yellow
}

MIN_GREEN_TIME = 10  # seconds
MAX_GREEN_TIME = 60  # seconds
YELLOW_TIME = 3      # seconds


def execute_action(tls_id, action, current_phase, time_in_phase):
    """
    Execute traffic signal action with safety checks
    
    Args:
        tls_id: Traffic light identifier
        action: Selected action (0-3)
        current_phase: Current phase index
        time_in_phase: Time elapsed in current phase
    
    Returns:
        executed: Boolean indicating if action was executed
        new_phase: New phase after execution
    """
    target_phase = ACTION_TO_PHASE[action]
    
    # Safety check 1: Minimum green time
    if time_in_phase < MIN_GREEN_TIME and current_phase != target_phase:
        # Can't switch yet
        return False, current_phase
    
    # Safety check 2: Maximum green time
    if time_in_phase >= MAX_GREEN_TIME:
        # Must switch
        traci.trafficlight.setPhase(tls_id, target_phase)
        return True, target_phase
    
    # Normal switching
    if current_phase != target_phase:
        traci.trafficlight.setPhase(tls_id, target_phase)
        return True, target_phase
    else:
        # Stay in current phase
        return False, current_phase
'''
    
    # Save templates
    code_dir = Path("src/sar_modules")
    code_dir.mkdir(parents=True, exist_ok=True)
    
    (code_dir / "state_extraction.py").write_text(state_template, encoding='utf-8')
    (code_dir / "reward_calculation.py").write_text(reward_template, encoding='utf-8')
    (code_dir / "action_execution.py").write_text(action_template, encoding='utf-8')
    
    print_status(f"State extraction: {code_dir / 'state_extraction.py'}", "success")
    print_status(f"Reward calculation: {code_dir / 'reward_calculation.py'}", "success")
    print_status(f"Action execution: {code_dir / 'action_execution.py'}", "success")
    
    return code_dir

# =============================================================================
# STEP 7: Update Checkpoint Status
# =============================================================================

def update_checkpoint_status():
    """Mark Checkpoint 3 as complete"""
    
    print(f"\n{Colors.YELLOW}{'='*70}{Colors.END}")
    print(f"{Colors.YELLOW}UPDATING CHECKPOINT STATUS{Colors.END}")
    print(f"{Colors.YELLOW}{'='*70}{Colors.END}\n")
    
    try:
        config_file = Path("config/project_config.json")
        
        if config_file.exists():
            with open(config_file, 'r', encoding='utf-8') as f:
                config = json.load(f)
        else:
            config = {"checkpoints": {}}
        
        if "3" not in config["checkpoints"]:
            config["checkpoints"]["3"] = {}
        
        config["checkpoints"]["3"]["status"] = "complete"
        config["checkpoints"]["3"]["completed_date"] = "2026-02-16"
        config["checkpoints"]["3"]["sar_frozen"] = True
        config["checkpoints"]["3"]["state_dim"] = STATE_SPACE["dimension"]
        config["checkpoints"]["3"]["action_dim"] = ACTION_SPACE["num_actions"]
        
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2)
        
        print_status("Checkpoint 3 marked complete", "success")
        return True
    
    except Exception as e:
        print_status(f"Could not update status: {e}", "warning")
        return False

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Execute complete SAR freeze process"""
    
    print("\n" + "="*70)
    print("CHECKPOINT 3: FREEZE STATE / ACTION / REWARD")
    print("="*70)
    print(f"{Colors.RED}⚠️  CRITICAL: These definitions are now FROZEN!{Colors.END}")
    print(f"{Colors.RED}⚠️  NO CHANGES allowed after this checkpoint!{Colors.END}")
    print("="*70)
    
    try:
        # Display definitions
        display_sar_definitions()
        
        # Validate
        print("\n")
        is_valid = validate_definitions()
        
        if not is_valid:
            print_status("\nValidation failed! Please fix errors before freezing.", "error")
            return 1
        
        # Create example
        create_example_sar()
        
        # Save configuration
        json_file, yaml_file = save_sar_config()
        
        # Generate paper docs
        latex_file = generate_paper_documentation()
        
        # Create implementation templates
        code_dir = create_implementation_templates()
        
        # Update checkpoint
        update_checkpoint_status()
        
        # Summary
        print("\n" + "="*70)
        print(f"{Colors.GREEN}✅ CHECKPOINT 3 COMPLETE - SAR FROZEN!{Colors.END}")
        print("="*70)
        
        print(f"\n{Colors.RED}🔒 FROZEN DEFINITIONS:{Colors.END}")
        print(f"   State dimension: {STATE_SPACE['dimension']}")
        print(f"   Action space: {ACTION_SPACE['num_actions']} discrete actions")
        print(f"   Reward: {REWARD_FUNCTION['formula']}")
        
        print("\n📁 Files Created:")
        print(f"   {json_file}")
        print(f"   {yaml_file}")
        print(f"   {latex_file}")
        print(f"   {code_dir}/*.py")
        
        print(f"\n{Colors.YELLOW}⚠️  IMPORTANT:{Colors.END}")
        print("   These definitions are now LOCKED for all remaining checkpoints!")
        print("   Any changes require re-running ALL subsequent checkpoints!")
        
        print("\n🎯 Next: Checkpoint 4 - Baseline Controllers")
        print("   python experiments/checkpoint_4/checkpoint_4_baselines.py")
        
        return 0
    
    except Exception as e:
        print("\n" + "="*70)
        print("❌ CHECKPOINT 3 FAILED")
        print("="*70)
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())