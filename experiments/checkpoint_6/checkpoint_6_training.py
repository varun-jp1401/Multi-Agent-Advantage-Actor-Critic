"""
Checkpoint 6: MA2C Training
Purpose: Train the MA2C model (THIS IS WHERE LEARNING HAPPENS!)
Paper Section: Experiments - Training

Run: python experiments/checkpoint_6/checkpoint_6_training.py
"""

import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datetime import datetime
import time

# Try to import TraCI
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

# =============================================================================
# IMPORT ARCHITECTURE FROM CHECKPOINT 5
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
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
    
    def forward(self, state):
        features = self.feature_layers(state)
        logits = self.policy_head(features)
        return F.softmax(logits, dim=-1)
    
    def get_action(self, state, deterministic=False):
        with torch.no_grad():
            if len(state.shape) == 1:
                state = state.unsqueeze(0)
            probs = self.forward(state)
            if deterministic:
                action = torch.argmax(probs, dim=-1)
            else:
                action = torch.multinomial(probs, 1).squeeze(-1)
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
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
    
    def forward(self, state):
        features = self.feature_layers(state)
        return self.value_head(features)

class MA2CAgent:
    def __init__(self, agent_id, state_dim, action_dim, actor, critic, device):
        self.agent_id = agent_id
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.actor = actor
        self.critic = critic
        self.device = device
        self.reset_trajectory()
    
    def reset_trajectory(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.values = []
    
    def select_action(self, state, deterministic=False):
        state_tensor = torch.FloatTensor(state).to(self.device)
        action = self.actor.get_action(state_tensor, deterministic)
        with torch.no_grad():
            value = self.critic(state_tensor.unsqueeze(0)).item()
        self.states.append(state)
        self.values.append(value)
        return action
    
    def store_transition(self, action, reward, done):
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
    
    def compute_advantages(self, gamma=0.99, tau=0.95):
        advantages = []
        gae = 0
        values = self.values + [0]
        for t in reversed(range(len(self.rewards))):
            delta = self.rewards[t] + gamma * values[t+1] * (1 - self.dones[t]) - values[t]
            gae = delta + gamma * tau * (1 - self.dones[t]) * gae
            advantages.insert(0, gae)
        return advantages

class MA2CTrainer:
    def __init__(self, actor, critic, device, actor_lr=3e-4, critic_lr=1e-3):
        self.actor = actor
        self.critic = critic
        self.device = device
        self.actor_optimizer = torch.optim.Adam(actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(critic.parameters(), lr=critic_lr)
    
    def update(self, agents, gamma=0.99, tau=0.95, entropy_coef=0.01):
        all_states = []
        all_actions = []
        all_advantages = []
        all_returns = []
        
        for agent in agents:
            advantages = agent.compute_advantages(gamma, tau)
            returns = [adv + val for adv, val in zip(advantages, agent.values)]
            all_states.extend(agent.states)
            all_actions.extend(agent.actions)
            all_advantages.extend(advantages)
            all_returns.extend(returns)
        
        states = torch.FloatTensor(all_states).to(self.device)
        actions = torch.LongTensor(all_actions).to(self.device)
        advantages = torch.FloatTensor(all_advantages).to(self.device)
        returns = torch.FloatTensor(all_returns).unsqueeze(-1).to(self.device)
        
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Update Critic
        self.critic_optimizer.zero_grad()
        values = self.critic(states)
        critic_loss = F.mse_loss(values, returns)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
        self.critic_optimizer.step()
        
        # Update Actor
        self.actor_optimizer.zero_grad()
        probs = self.actor(states)
        log_probs = torch.log(probs.gather(1, actions.unsqueeze(-1)) + 1e-8)
        actor_loss = -(log_probs.squeeze(-1) * advantages).mean()
        entropy = -(probs * torch.log(probs + 1e-8)).sum(-1).mean()
        actor_loss = actor_loss - entropy_coef * entropy
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
        self.actor_optimizer.step()
        
        for agent in agents:
            agent.reset_trajectory()
        
        return {
            'actor_loss': actor_loss.item(),
            'critic_loss': critic_loss.item(),
            'entropy': entropy.item()
        }

# =============================================================================
# STATE EXTRACTION & REWARD (FROM CHECKPOINT 3)
# =============================================================================

def extract_lane_state(lane_id, current_phase, time_since_green):
    """Extract 8D state from SUMO"""
    queue = min(traci.lane.getLastStepHaltingNumber(lane_id) / 50.0, 1.0)
    waiting = min(traci.lane.getWaitingTime(lane_id) / 300.0, 1.0)
    occupancy = traci.lane.getLastStepOccupancy(lane_id) / 100.0
    time_norm = min(time_since_green / 120.0, 1.0)
    
    phase_one_hot = np.zeros(4)
    phase_one_hot[current_phase] = 1.0
    
    return np.array([queue, waiting, occupancy, time_norm, *phase_one_hot], dtype=np.float32)

def calculate_reward(lane_ids):
    """Calculate reward using frozen formula: r = -(1.0*wait + 0.5*queue)"""
    total_waiting = sum(traci.lane.getWaitingTime(lid) for lid in lane_ids)
    total_queue = sum(traci.lane.getLastStepHaltingNumber(lid) for lid in lane_ids)
    return -(1.0 * total_waiting + 0.5 * total_queue)

# =============================================================================
# TRAINING LOOP
# =============================================================================

def train_ma2c(num_episodes=100, save_frequency=10):
    """Main training loop"""
    
    print("\n" + "="*70)
    print("CHECKPOINT 6: MA2C TRAINING")
    print("="*70)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Load SAR config
    sar_file = Path("config/sar_config_FROZEN.json")
    with open(sar_file) as f:
        sar_config = json.load(f)
    
    state_dim = sar_config['state_space']['dimension']
    action_dim = sar_config['action_space']['num_actions']
    
    print(f"\n📐 Configuration:")
    print(f"  State dim: {state_dim}")
    print(f"  Action dim: {action_dim}")
    print(f"  Episodes: {num_episodes}")
    
    # Create networks
    print(f"\n🏗️  Creating networks...")
    actor = SharedActor(state_dim, action_dim).to(device)
    critic = SharedCritic(state_dim).to(device)
    trainer = MA2CTrainer(actor, critic, device)
    
    print_status(f"Actor on {device}", "success")
    print_status(f"Critic on {device}", "success")
    
    # SUMO config
    sumo_config = "data/networks/grid_2x2/scenario.sumocfg"
    
    # Metrics storage
    episode_rewards = []
    episode_waiting_times = []
    episode_queue_lengths = []
    actor_losses = []
    critic_losses = []
    
    # Create results directory
    results_dir = Path("results/checkpoints/checkpoint_6")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    best_reward = -float('inf')
    
    print(f"\n{Colors.CYAN}{'='*70}{Colors.END}")
    print(f"{Colors.CYAN}STARTING TRAINING{Colors.END}")
    print(f"{Colors.CYAN}{'='*70}{Colors.END}\n")
    
    start_time = time.time()
    
    for episode in range(num_episodes):
        # Start SUMO
        sumo_cmd = [
            "sumo",
            "-c", sumo_config,
            "--no-warnings",
            "--no-step-log",
            "--time-to-teleport", "-1",
            "--seed", str(42 + episode)
        ]
        
        traci.start(sumo_cmd)
        
        try:
            # Get traffic lights and lanes
            tls_ids = traci.trafficlight.getIDList()
            all_lanes = []
            for tls_id in tls_ids:
                lanes = traci.trafficlight.getControlledLanes(tls_id)
                all_lanes.extend([l for l in lanes if not l.startswith(':')])
            all_lanes = list(set(all_lanes))
            
            # Create agents
            agents = {}
            for lane_id in all_lanes:
                agent = MA2CAgent(lane_id, state_dim, action_dim, actor, critic, device)
                agents[lane_id] = agent
            
            # Track phases
            phase_timers = {tls_id: 0 for tls_id in tls_ids}
            current_phases = {tls_id: 0 for tls_id in tls_ids}
            
            # Episode metrics
            episode_reward = 0
            episode_waiting = 0
            episode_queue = 0
            step = 0
            max_steps = 720  # 1 hour @ 5s steps
            
            while step < max_steps and traci.simulation.getMinExpectedNumber() > 0:
                # Every 5 seconds
                if step % 5 == 0:
                    # Get states
                    states = {}
                    for lane_id in all_lanes:
                        tls_id = [tid for tid in tls_ids if lane_id in traci.trafficlight.getControlledLanes(tid)][0]
                        state = extract_lane_state(lane_id, current_phases[tls_id], phase_timers[tls_id])
                        states[lane_id] = state
                    
                    # Select actions
                    actions = {}
                    for lane_id, state in states.items():
                        action = agents[lane_id].select_action(state)
                        actions[lane_id] = action
                    
                    # Execute actions (simple: take mode of lane actions per TLS)
                    for tls_id in tls_ids:
                        tls_lanes = [l for l in all_lanes if l in traci.trafficlight.getControlledLanes(tls_id)]
                        tls_actions = [actions[l] for l in tls_lanes if l in actions]
                        if tls_actions:
                            # Take most common action
                            target_phase = max(set(tls_actions), key=tls_actions.count)
                            
                            # Apply with safety check
                            if phase_timers[tls_id] >= 10:  # Min green
                                traci.trafficlight.setPhase(tls_id, target_phase)
                                if target_phase != current_phases[tls_id]:
                                    phase_timers[tls_id] = 0
                                    current_phases[tls_id] = target_phase
                    
                    # Calculate reward
                    reward = calculate_reward(all_lanes)
                    
                    # Store transitions
                    for lane_id in all_lanes:
                        agents[lane_id].store_transition(actions[lane_id], reward / len(all_lanes), False)
                    
                    episode_reward += reward
                    episode_waiting += sum(traci.lane.getWaitingTime(l) for l in all_lanes)
                    episode_queue += sum(traci.lane.getLastStepHaltingNumber(l) for l in all_lanes)
                
                # Step simulation
                traci.simulationStep()
                
                # Update phase timers
                for tls_id in tls_ids:
                    phase_timers[tls_id] += 1
                
                step += 1
            
            # Update networks
            losses = trainer.update(list(agents.values()))
            
            # Store metrics
            avg_waiting = episode_waiting / max(step // 5, 1)
            avg_queue = episode_queue / max(step // 5, 1)
            
            episode_rewards.append(episode_reward)
            episode_waiting_times.append(avg_waiting)
            episode_queue_lengths.append(avg_queue)
            actor_losses.append(losses['actor_loss'])
            critic_losses.append(losses['critic_loss'])
            
            # Print progress
            if (episode + 1) % 5 == 0:
                elapsed = time.time() - start_time
                print(f"Episode {episode+1:3d}/{num_episodes} | "
                      f"Reward: {episode_reward:7.1f} | "
                      f"Wait: {avg_waiting:5.1f}s | "
                      f"Queue: {avg_queue:4.1f} | "
                      f"A_loss: {losses['actor_loss']:.3f} | "
                      f"C_loss: {losses['critic_loss']:.3f} | "
                      f"Time: {elapsed:.0f}s")
            
            # Save best model
            if episode_reward > best_reward:
                best_reward = episode_reward
                torch.save({
                    'episode': episode,
                    'actor': actor.state_dict(),
                    'critic': critic.state_dict(),
                    'reward': episode_reward
                }, results_dir / "best_model.pt")
            
            # Periodic checkpoint
            if (episode + 1) % save_frequency == 0:
                torch.save({
                    'episode': episode,
                    'actor': actor.state_dict(),
                    'critic': critic.state_dict(),
                    'optimizer_actor': trainer.actor_optimizer.state_dict(),
                    'optimizer_critic': trainer.critic_optimizer.state_dict()
                }, results_dir / f"checkpoint_ep{episode+1}.pt")
        
        finally:
            traci.close()
    
    # Save final results
    results = {
        'num_episodes': num_episodes,
        'episode_rewards': episode_rewards,
        'episode_waiting_times': episode_waiting_times,
        'episode_queue_lengths': episode_queue_lengths,
        'actor_losses': actor_losses,
        'critic_losses': critic_losses,
        'best_reward': best_reward,
        'final_waiting_time': np.mean(episode_waiting_times[-10:]),
        'final_queue_length': np.mean(episode_queue_lengths[-10:])
    }
    
    with open(results_dir / "training_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{Colors.GREEN}{'='*70}{Colors.END}")
    print(f"{Colors.GREEN}✅ TRAINING COMPLETE!{Colors.END}")
    print(f"{Colors.GREEN}{'='*70}{Colors.END}\n")
    
    print(f"📊 Final Performance:")
    print(f"  Best reward: {best_reward:.1f}")
    print(f"  Final waiting time: {results['final_waiting_time']:.2f}s")
    print(f"  Final queue length: {results['final_queue_length']:.2f}")
    
    print(f"\n📁 Saved:")
    print(f"  {results_dir / 'best_model.pt'}")
    print(f"  {results_dir / 'training_results.json'}")
    
    total_time = time.time() - start_time
    print(f"\n⏱️  Total time: {total_time/60:.1f} minutes")
    
    return results

# =============================================================================
# MAIN
# =============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=100, help='Number of episodes')
    parser.add_argument('--save_freq', type=int, default=10, help='Save frequency')
    args = parser.parse_args()
    
    results = train_ma2c(num_episodes=args.episodes, save_frequency=args.save_freq)
    
    # Update checkpoint status
    try:
        config_file = Path("config/project_config.json")
        if config_file.exists():
            with open(config_file) as f:
                config = json.load(f)
        else:
            config = {"checkpoints": {}}
        
        if "6" not in config["checkpoints"]:
            config["checkpoints"]["6"] = {}
        
        config["checkpoints"]["6"]["status"] = "complete"
        config["checkpoints"]["6"]["episodes_trained"] = args.episodes
        config["checkpoints"]["6"]["final_waiting"] = results['final_waiting_time']
        
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
    except:
        pass
    
    print(f"\n🎯 Next: Checkpoint 7 - Evaluation & Comparison")

if __name__ == "__main__":
    main()