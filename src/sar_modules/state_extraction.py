"""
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
