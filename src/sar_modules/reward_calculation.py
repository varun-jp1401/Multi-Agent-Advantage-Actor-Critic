"""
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
