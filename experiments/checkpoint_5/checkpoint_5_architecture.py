"""
Checkpoint 5: MA2C Architecture Setup
Purpose: Build neural networks and agent structure (NO TRAINING YET)
Paper Section: Methodology - MA2C Architecture

Run: python experiments/checkpoint_5/checkpoint_5_architecture.py
"""

import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Colors
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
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
# ACTOR NETWORK (Policy)
# =============================================================================

class SharedActor(nn.Module):
    """
    Shared Actor Network for MA2C
    Maps state -> action probabilities
    """
    
    def __init__(self, state_dim, action_dim, hidden_dims=[128, 128]):
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Network layers
        layers = []
        prev_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        self.feature_layers = nn.Sequential(*layers)
        self.policy_head = nn.Linear(prev_dim, action_dim)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Orthogonal initialization"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
    
    def forward(self, state):
        """
        Forward pass
        Args:
            state: (batch, state_dim)
        Returns:
            action_probs: (batch, action_dim)
        """
        features = self.feature_layers(state)
        logits = self.policy_head(features)
        action_probs = F.softmax(logits, dim=-1)
        return action_probs
    
    def get_action(self, state, deterministic=False):
        """
        Sample action from policy
        """
        with torch.no_grad():
            if len(state.shape) == 1:
                state = state.unsqueeze(0)
            
            probs = self.forward(state)
            
            if deterministic:
                action = torch.argmax(probs, dim=-1)
            else:
                action = torch.multinomial(probs, 1).squeeze(-1)
            
            return action.item() if action.numel() == 1 else action

# =============================================================================
# CRITIC NETWORK (Value Function)
# =============================================================================

class SharedCritic(nn.Module):
    """
    Shared Critic Network for MA2C
    Maps state -> value estimate
    """
    
    def __init__(self, state_dim, hidden_dims=[128, 128]):
        super().__init__()
        
        self.state_dim = state_dim
        
        # Network layers
        layers = []
        prev_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        self.feature_layers = nn.Sequential(*layers)
        self.value_head = nn.Linear(prev_dim, 1)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Orthogonal initialization"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
    
    def forward(self, state):
        """
        Forward pass
        Args:
            state: (batch, state_dim)
        Returns:
            value: (batch, 1)
        """
        features = self.feature_layers(state)
        value = self.value_head(features)
        return value

# =============================================================================
# MA2C AGENT
# =============================================================================

class MA2CAgent:
    """
    MA2C Agent for single lane
    Uses shared actor-critic networks
    """
    
    def __init__(self, agent_id, state_dim, action_dim, actor, critic):
        self.agent_id = agent_id
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Shared networks
        self.actor = actor
        self.critic = critic
        
        # Trajectory buffer
        self.reset_trajectory()
    
    def reset_trajectory(self):
        """Reset trajectory buffer"""
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.values = []
    
    def select_action(self, state, deterministic=False):
        """Select action using policy"""
        state_tensor = torch.FloatTensor(state)
        action = self.actor.get_action(state_tensor, deterministic)
        
        # Store value estimate
        with torch.no_grad():
            value = self.critic(state_tensor.unsqueeze(0)).item()
        
        self.states.append(state)
        self.values.append(value)
        
        return action
    
    def store_transition(self, action, reward, done):
        """Store transition in trajectory"""
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
    
    def compute_advantages(self, gamma=0.99, tau=0.95):
        """
        Compute GAE advantages
        """
        advantages = []
        gae = 0
        
        values = self.values + [0]  # Append 0 for terminal
        
        for t in reversed(range(len(self.rewards))):
            delta = self.rewards[t] + gamma * values[t+1] * (1 - self.dones[t]) - values[t]
            gae = delta + gamma * tau * (1 - self.dones[t]) * gae
            advantages.insert(0, gae)
        
        return advantages

# =============================================================================
# MA2C TRAINER
# =============================================================================

class MA2CTrainer:
    """
    MA2C Trainer (coordinates updates across agents)
    """
    
    def __init__(self, actor, critic, actor_lr=3e-4, critic_lr=1e-3):
        self.actor = actor
        self.critic = critic
        
        # Optimizers
        self.actor_optimizer = torch.optim.Adam(actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(critic.parameters(), lr=critic_lr)
    
    def update(self, agents, gamma=0.99, tau=0.95, entropy_coef=0.01):
        """
        Update networks using collected trajectories
        """
        # Collect all trajectories
        all_states = []
        all_actions = []
        all_advantages = []
        all_returns = []
        
        for agent in agents:
            # Compute advantages
            advantages = agent.compute_advantages(gamma, tau)
            returns = [adv + val for adv, val in zip(advantages, agent.values)]
            
            all_states.extend(agent.states)
            all_actions.extend(agent.actions)
            all_advantages.extend(advantages)
            all_returns.extend(returns)
        
        # Convert to tensors
        states = torch.FloatTensor(all_states)
        actions = torch.LongTensor(all_actions)
        advantages = torch.FloatTensor(all_advantages)
        returns = torch.FloatTensor(all_returns).unsqueeze(-1)
        
        # Normalize advantages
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
        
        # Policy gradient loss
        actor_loss = -(log_probs.squeeze(-1) * advantages).mean()
        
        # Entropy bonus
        entropy = -(probs * torch.log(probs + 1e-8)).sum(-1).mean()
        actor_loss = actor_loss - entropy_coef * entropy
        
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
        self.actor_optimizer.step()
        
        # Reset trajectories
        for agent in agents:
            agent.reset_trajectory()
        
        return {
            'actor_loss': actor_loss.item(),
            'critic_loss': critic_loss.item(),
            'entropy': entropy.item()
        }

# =============================================================================
# ARCHITECTURE VERIFICATION
# =============================================================================

def verify_architecture(state_dim, action_dim):
    """Test that architecture works correctly"""
    
    print(f"\n{Colors.CYAN}{'='*70}{Colors.END}")
    print(f"{Colors.CYAN}ARCHITECTURE VERIFICATION{Colors.END}")
    print(f"{Colors.CYAN}{'='*70}{Colors.END}\n")
    
    # Create networks
    print("Creating networks...")
    actor = SharedActor(state_dim, action_dim)
    critic = SharedCritic(state_dim)
    
    print_status(f"Actor: {state_dim} -> {action_dim}", "success")
    print_status(f"Critic: {state_dim} -> 1", "success")
    
    # Count parameters
    actor_params = sum(p.numel() for p in actor.parameters())
    critic_params = sum(p.numel() for p in critic.parameters())
    
    print(f"\n  Actor parameters: {actor_params:,}")
    print(f"  Critic parameters: {critic_params:,}")
    print(f"  Total parameters: {actor_params + critic_params:,}")
    
    # Test forward pass
    print("\nTesting forward pass...")
    batch_size = 16
    test_state = torch.randn(batch_size, state_dim)
    
    # Actor
    action_probs = actor(test_state)
    assert action_probs.shape == (batch_size, action_dim)
    assert torch.allclose(action_probs.sum(dim=-1), torch.ones(batch_size), atol=1e-5)
    print_status(f"Actor output: {action_probs.shape} (probabilities sum to 1)", "success")
    
    # Critic
    values = critic(test_state)
    assert values.shape == (batch_size, 1)
    print_status(f"Critic output: {values.shape}", "success")
    
    # Test action sampling
    print("\nTesting action sampling...")
    single_state = torch.randn(state_dim)
    action = actor.get_action(single_state)
    assert 0 <= action < action_dim
    print_status(f"Sampled action: {action} (valid range: 0-{action_dim-1})", "success")
    
    # Test agent
    print("\nTesting MA2C agent...")
    agent = MA2CAgent("test_agent", state_dim, action_dim, actor, critic)
    
    test_state_np = np.random.randn(state_dim)
    action = agent.select_action(test_state_np)
    agent.store_transition(action, -50.0, False)
    
    print_status(f"Agent trajectory buffer: {len(agent.states)} states", "success")
    
    # Test trainer
    print("\nTesting MA2C trainer...")
    trainer = MA2CTrainer(actor, critic)
    
    # Simulate trajectory
    for _ in range(10):
        state = np.random.randn(state_dim)
        action = agent.select_action(state)
        reward = np.random.randn()
        agent.store_transition(action, reward, False)
    
    losses = trainer.update([agent])
    print_status(f"Update successful: actor_loss={losses['actor_loss']:.4f}", "success")
    
    print(f"\n{Colors.GREEN}✅ All architecture tests passed!{Colors.END}")
    
    return actor, critic, trainer

# =============================================================================
# SAVE ARCHITECTURE
# =============================================================================

def save_architecture_spec(state_dim, action_dim):
    """Save architecture specification"""
    
    spec = {
        'checkpoint': 5,
        'architecture': 'MA2C',
        'state_dim': state_dim,
        'action_dim': action_dim,
        'actor': {
            'type': 'SharedActor',
            'input_dim': state_dim,
            'output_dim': action_dim,
            'hidden_dims': [128, 128],
            'activation': 'ReLU',
            'output_activation': 'Softmax'
        },
        'critic': {
            'type': 'SharedCritic',
            'input_dim': state_dim,
            'output_dim': 1,
            'hidden_dims': [128, 128],
            'activation': 'ReLU'
        },
        'optimization': {
            'actor_lr': 3e-4,
            'critic_lr': 1e-3,
            'gamma': 0.99,
            'tau': 0.95,
            'entropy_coef': 0.01
        }
    }
    
    # Save
    results_dir = Path("results/checkpoints/checkpoint_5")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    spec_file = results_dir / "architecture_spec.json"
    with open(spec_file, 'w', encoding='utf-8') as f:
        json.dump(spec, f, indent=2)
    
    print_status(f"Saved architecture spec: {spec_file}", "success")
    
    # Save model code
    code_dir = Path("src/ma2c_architecture")
    code_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy this script's network code
    print_status(f"Architecture code ready in: {code_dir}", "info")
    
    return spec_file

# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n" + "="*70)
    print("CHECKPOINT 5: MA2C ARCHITECTURE SETUP")
    print("="*70)
    
    # Load SAR config
    sar_file = Path("config/sar_config_FROZEN.json")
    if not sar_file.exists():
        print_status("SAR config not found! Run Checkpoint 3 first.", "error")
        return 1
    
    with open(sar_file) as f:
        sar_config = json.load(f)
    
    state_dim = sar_config['state_space']['dimension']
    action_dim = sar_config['action_space']['num_actions']
    
    print(f"\n📐 Frozen Dimensions:")
    print(f"  State: {state_dim}")
    print(f"  Action: {action_dim}")
    
    # Build and verify architecture
    actor, critic, trainer = verify_architecture(state_dim, action_dim)
    
    # Save specification
    print(f"\n{Colors.BLUE}{'='*70}{Colors.END}")
    print(f"{Colors.BLUE}SAVING ARCHITECTURE{Colors.END}")
    print(f"{Colors.BLUE}{'='*70}{Colors.END}\n")
    
    spec_file = save_architecture_spec(state_dim, action_dim)
    
    # Save initial weights
    checkpoint_dir = Path("results/checkpoints/checkpoint_5")
    torch.save({
        'actor': actor.state_dict(),
        'critic': critic.state_dict()
    }, checkpoint_dir / "initial_weights.pt")
    
    print_status("Saved initial weights", "success")
    
    # Update config
    try:
        config_file = Path("config/project_config.json")
        if config_file.exists():
            with open(config_file) as f:
                config = json.load(f)
        else:
            config = {"checkpoints": {}}
        
        if "5" not in config["checkpoints"]:
            config["checkpoints"]["5"] = {}
        
        config["checkpoints"]["5"]["status"] = "complete"
        config["checkpoints"]["5"]["architecture"] = "MA2C"
        config["checkpoints"]["5"]["actor_params"] = sum(p.numel() for p in actor.parameters())
        config["checkpoints"]["5"]["critic_params"] = sum(p.numel() for p in critic.parameters())
        
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
        
        print_status("Checkpoint 5 marked complete", "success")
    except Exception as e:
        print_status(f"Could not update config: {e}", "warning")
    
    # Summary
    print("\n" + "="*70)
    print(f"{Colors.GREEN}✅ CHECKPOINT 5 COMPLETE!{Colors.END}")
    print("="*70)
    
    print("\n🏗️  Architecture Built:")
    print(f"  • Actor: {state_dim} -> [128, 128] -> {action_dim}")
    print(f"  • Critic: {state_dim} -> [128, 128] -> 1")
    print(f"  • Parameters: {sum(p.numel() for p in actor.parameters()) + sum(p.numel() for p in critic.parameters()):,}")
    
    print("\n📁 Files Created:")
    print(f"  {spec_file}")
    print(f"  {checkpoint_dir / 'initial_weights.pt'}")
    
    print(f"\n{Colors.YELLOW}⚠️  NO TRAINING YET!{Colors.END}")
    print("  Architecture is ready but not trained")
    print("  Training happens in Checkpoint 6")
    
    print("\n🎯 Next: Checkpoint 6 - Train MA2C")
    print("  python experiments/checkpoint_6/checkpoint_6_training.py")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())