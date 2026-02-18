"""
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
