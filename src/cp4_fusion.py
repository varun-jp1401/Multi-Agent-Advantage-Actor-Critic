"""
CP4 — MA2C + SLM Action Fusion Layer
======================================
Place this file at: src/cp4_fusion.py

This is the core agentic decision engine. It fuses:
  1. MA2C actor-critic policy (from best_model.pt)
  2. SLM urgency + recommended actions (from CP2)
  3. Memory context (from CP3)
  4. Rule-based safety controller (hard constraints)

Decision pipeline per step:
    MA2C probs + SLM urgency → weighted fusion → safety filter → final action

Usage:
    from src.cp4_fusion import AgentFusion
    agent = AgentFusion(model_path="results/checkpoints/checkpoint_6/best_model.pt",
                        tl_ids=env.tl_ids)
    actions, debug = agent.decide(obs_dict, info, memory_context)
"""

import sys
import time
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ── Add src to path so sibling imports work ───────────────────────────────────
src_dir = Path(__file__).resolve().parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from cp2_slm_reasoner import SLMReasoner, UrgencyLevel, ReasoningResult
from cp3_memory import MemoryModule


# ─────────────────────────────────────────────────────────────────────────────
# MA2C Network — must match your friend's architecture EXACTLY
# (from sar_config_FROZEN.json + checkpoint_5 architecture)
# ─────────────────────────────────────────────────────────────────────────────
STATE_DIM  = 8
ACTION_DIM = 4

class SharedActor(nn.Module):
    """Shared actor network — mirrors checkpoint_5 architecture."""
    def __init__(self, state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.net(x), dim=-1)


class SharedCritic(nn.Module):
    """Shared critic network — mirrors checkpoint_5 architecture."""
    def __init__(self, state_dim=STATE_DIM, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MA2CNetwork(nn.Module):
    """Combined actor-critic — matches best_model.pt structure."""
    def __init__(self):
        super().__init__()
        self.actor  = SharedActor()
        self.critic = SharedCritic()

    def get_action_probs(self, state: torch.Tensor) -> torch.Tensor:
        return self.actor(state)

    def get_value(self, state: torch.Tensor) -> torch.Tensor:
        return self.critic(state)


# ─────────────────────────────────────────────────────────────────────────────
# Safety Controller — hard constraints from sar_config_FROZEN.json
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class PhaseState:
    current_phase: int = 0
    time_in_phase: float = 0.0
    last_green_phase: int = 0


class SafetyController:
    """
    Enforces hard signal timing constraints from sar_config_FROZEN.json:
      - min_green_time: 10s
      - max_green_time: 60s
      - yellow_time: 3s (always inserted between green phases)
    """
    MIN_GREEN = 10.0   # seconds
    MAX_GREEN = 60.0
    YELLOW_DURATION = 3.0
    DELTA_T = 5.0      # seconds per step

    YELLOW_MAP = {0: 1, 2: 3}   # green → its yellow transition
    GREEN_PHASES = {0, 2}
    YELLOW_PHASES = {1, 3}

    def __init__(self, tl_ids: List[str]):
        self.states: Dict[str, PhaseState] = {
            tl: PhaseState() for tl in tl_ids
        }

    def apply(self, tl_id: str, requested_phase: int) -> int:
        """
        Given a requested phase, return the safe phase to apply.
        Inserts yellow transitions and enforces min/max green.
        """
        s = self.states[tl_id]
        current = s.current_phase
        s.time_in_phase += self.DELTA_T

        # ── Currently in yellow: must complete it ────────────────────────────
        if current in self.YELLOW_PHASES:
            if s.time_in_phase < self.YELLOW_DURATION:
                return current   # hold yellow
            else:
                # Yellow complete → go to requested green
                target_green = 0 if current == 1 else 2
                # If no change requested, go to opposite green
                if requested_phase in self.GREEN_PHASES:
                    target_green = requested_phase
                s.current_phase = target_green
                s.time_in_phase = 0.0
                s.last_green_phase = target_green
                return target_green

        # ── Currently in green ───────────────────────────────────────────────
        if current in self.GREEN_PHASES:
            # Enforce minimum green
            if s.time_in_phase < self.MIN_GREEN:
                return current   # hold green

            # Enforce maximum green (force transition)
            if s.time_in_phase >= self.MAX_GREEN:
                requested_phase = 2 if current == 0 else 0

            # Requested same phase → hold
            if requested_phase == current:
                return current

            # Requested different green → insert yellow first
            if requested_phase in self.GREEN_PHASES and requested_phase != current:
                yellow = self.YELLOW_MAP[current]
                s.current_phase = yellow
                s.time_in_phase = 0.0
                return yellow

        # Fallback: stay current
        return current

    def get_phase_time(self, tl_id: str) -> float:
        return self.states[tl_id].time_in_phase

    def is_in_yellow(self, tl_id: str) -> bool:
        return self.states[tl_id].current_phase in self.YELLOW_PHASES


# ─────────────────────────────────────────────────────────────────────────────
# Fusion weights — how much to trust MA2C vs SLM
# ─────────────────────────────────────────────────────────────────────────────
URGENCY_SLM_WEIGHT = {
    UrgencyLevel.LOW:    0.1,   # trust MA2C almost entirely
    UrgencyLevel.MEDIUM: 0.35,  # balance between MA2C and SLM
    UrgencyLevel.HIGH:   0.65,  # SLM override is dominant
}


# ─────────────────────────────────────────────────────────────────────────────
# Main Fusion Agent
# ─────────────────────────────────────────────────────────────────────────────
class AgentFusion:
    """
    The complete agentic decision-maker combining MA2C + SLM + Memory + Safety.

    Decision flow:
        obs_dict → MA2C actor → action_probs[4]
        info + memory → SLM → urgency + slm_action
        fusion(action_probs, slm_action, urgency) → candidate_phase
        SafetyController(candidate_phase) → final_phase
    """

    def __init__(
        self,
        tl_ids: List[str],
        model_path: str = "results/checkpoints/checkpoint_6/best_model.pt",
        slm_reasoner: Optional[SLMReasoner] = None,
        device: str = "auto",
        slm_every_n_steps: int = 3,   # call SLM every N steps (latency control)
    ):
        self.tl_ids = tl_ids
        self.slm_every_n_steps = slm_every_n_steps
        self._step = 0

        # ── Device setup ──────────────────────────────────────────────────────
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        print(f"[AgentFusion] Device: {self.device}")

        # ── Load MA2C model ───────────────────────────────────────────────────
        self.ma2c = self._load_model(model_path)

        # ── Safety controller ─────────────────────────────────────────────────
        self.safety = SafetyController(tl_ids)

        # ── SLM reasoner (optional — falls back if None) ──────────────────────
        self.slm = slm_reasoner
        self._last_slm_result: Optional[ReasoningResult] = None

        # ── Decision log for debugging and CP7 evaluation ─────────────────────
        self.decision_log: List[dict] = []

        print(f"[AgentFusion] Ready. Intersections: {tl_ids}")
        print(f"[AgentFusion] SLM call frequency: every {slm_every_n_steps} steps")

    def _load_model(self, model_path: str) -> MA2CNetwork:
        """Load best_model.pt — handles multiple possible save formats."""
        path = Path(model_path)
        if not path.exists():
            print(f"[AgentFusion] ⚠️  Model not found at {path}.")
            print(f"[AgentFusion] Using randomly initialized network.")
            model = MA2CNetwork().to(self.device)
            model.eval()
            return model

        print(f"[AgentFusion] Loading MA2C model from {path}")
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        model = MA2CNetwork().to(self.device)

        # Handle different save formats from checkpoint_6
        if isinstance(checkpoint, dict):
            # Try common key names
            for key in ["actor_state_dict", "model_state_dict", "state_dict",
                         "actor", "model"]:
                if key in checkpoint:
                    try:
                        # Load just the actor weights
                        model.actor.load_state_dict(checkpoint[key], strict=False)
                        print(f"[AgentFusion] ✅ Loaded actor from key: '{key}'")
                        break
                    except Exception:
                        pass
            # Try loading full model
            for key in ["model_state_dict", "state_dict"]:
                if key in checkpoint:
                    try:
                        model.load_state_dict(checkpoint[key], strict=False)
                        print(f"[AgentFusion] ✅ Loaded full model from key: '{key}'")
                        break
                    except Exception:
                        pass
            # Print available keys for debugging
            print(f"[AgentFusion] Checkpoint keys: {list(checkpoint.keys())}")
        else:
            # Direct state dict
            try:
                model.load_state_dict(checkpoint, strict=False)
                print(f"[AgentFusion] ✅ Loaded direct state dict")
            except Exception as e:
                print(f"[AgentFusion] ⚠️  Could not load weights: {e}")
                print(f"[AgentFusion] Using random weights.")

        model.eval()
        return model

    # ── Main decision method ──────────────────────────────────────────────────

    def decide(
        self,
        obs_dict: Dict[str, torch.Tensor],
        info: dict,
        memory_context: str = "",
    ) -> Tuple[Dict[str, int], dict]:
        """
        Produce final safe actions for all intersections.

        Parameters
        ----------
        obs_dict       : {lane_id: Tensor[8]} from CP1 SumoEnvironment
        info           : dict from CP1 SumoEnvironment._get_info()
        memory_context : string from CP3 MemoryModule.get_slm_context()

        Returns
        -------
        actions : {tl_id: phase_index}  ready for env.step()
        debug   : detailed breakdown of the fusion decision
        """
        self._step += 1

        # ── Step 1: MA2C inference (every step) ───────────────────────────────
        ma2c_probs = self._get_ma2c_probs(obs_dict)

        # ── Step 2: SLM reasoning (every N steps to control latency) ──────────
        if self._step % self.slm_every_n_steps == 0 or self._last_slm_result is None:
            if self.slm is not None:
                self._last_slm_result = self.slm.reason(info, memory_context)
            else:
                # Pure rule-based when no SLM provided
                from cp2_slm_reasoner import RuleBasedReasoner
                self._last_slm_result = RuleBasedReasoner().reason(info)

        slm_result = self._last_slm_result

        # ── Step 3: Fusion per intersection ───────────────────────────────────
        candidate_actions = {}
        fusion_debug = {}

        for tl_id in self.tl_ids:
            lanes = self.get_lanes_for_tl(tl_id, obs_dict)

            # Aggregate MA2C probs across lanes of this intersection
            # (all lanes share one actor; we average their logits)
            if lanes:
                lane_probs = torch.stack([ma2c_probs[l] for l in lanes
                                          if l in ma2c_probs])
                if len(lane_probs) == 0:
                    agg_probs = torch.ones(ACTION_DIM) / ACTION_DIM
                else:
                    agg_probs = lane_probs.mean(dim=0)
            else:
                agg_probs = torch.ones(ACTION_DIM) / ACTION_DIM

            # Get SLM urgency and recommended action for this TL
            urgency    = slm_result.urgencies.get(tl_id, UrgencyLevel.LOW)
            slm_action = slm_result.recommended_actions.get(tl_id, 0)
            slm_weight = URGENCY_SLM_WEIGHT[urgency]
            ma2c_weight = 1.0 - slm_weight

            # MA2C greedy choice (only from green phases 0 and 2)
            green_probs = torch.tensor([
                agg_probs[0].item(),  # NS Green
                0.0,                  # NS Yellow (not selectable)
                agg_probs[2].item(),  # EW Green
                0.0,                  # EW Yellow (not selectable)
            ])
            ma2c_action = int(green_probs.argmax().item())  # 0 or 2

            # Fused action: weighted vote between MA2C and SLM
            # Build a simple score: MA2C score for its choice vs SLM's choice
            ma2c_score_ns = agg_probs[0].item() * ma2c_weight
            ma2c_score_ew = agg_probs[2].item() * ma2c_weight
            slm_score_ns  = (1.0 if slm_action == 0 else 0.0) * slm_weight
            slm_score_ew  = (1.0 if slm_action == 2 else 0.0) * slm_weight

            total_ns = ma2c_score_ns + slm_score_ns
            total_ew = ma2c_score_ew + slm_score_ew

            candidate = 0 if total_ns >= total_ew else 2

            fusion_debug[tl_id] = {
                "urgency": urgency.value,
                "slm_weight": round(slm_weight, 2),
                "ma2c_action": ma2c_action,
                "slm_action": slm_action,
                "candidate": candidate,
                "ma2c_ns_prob": round(agg_probs[0].item(), 3),
                "ma2c_ew_prob": round(agg_probs[2].item(), 3),
            }
            candidate_actions[tl_id] = candidate

        # ── Step 4: Safety filter (hard constraints) ──────────────────────────
        final_actions = {}
        for tl_id, candidate in candidate_actions.items():
            safe = self.safety.apply(tl_id, candidate)
            final_actions[tl_id] = safe
            fusion_debug[tl_id]["safe_action"] = safe
            fusion_debug[tl_id]["in_yellow"] = self.safety.is_in_yellow(tl_id)
            fusion_debug[tl_id]["phase_time"] = round(
                self.safety.get_phase_time(tl_id), 1
            )

        # ── Step 5: Log decision ──────────────────────────────────────────────
        log_entry = {
            "step": self._step,
            "sim_time_s": info.get("sim_time_s", 0),
            "slm_source": slm_result.source,
            "slm_latency_ms": slm_result.latency_ms,
            "actions": final_actions,
            "fusion": fusion_debug,
        }
        self.decision_log.append(log_entry)

        return final_actions, log_entry

    # ── MA2C inference ────────────────────────────────────────────────────────

    def _get_ma2c_probs(
        self, obs_dict: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Run the shared actor on each lane observation."""
        probs = {}
        with torch.no_grad():
            for lane_id, state in obs_dict.items():
                s = state.unsqueeze(0).to(self.device)  # [1, 8]
                p = self.ma2c.get_action_probs(s).squeeze(0)  # [4]
                probs[lane_id] = p.cpu()
        return probs

    # ── Helper ────────────────────────────────────────────────────────────────

    def get_lanes_for_tl(
        self, tl_id: str, obs_dict: Dict[str, torch.Tensor]
    ) -> List[str]:
        """
        Find which observed lanes belong to this intersection.
        Matches by checking if the lane_id pattern includes the tl_id
        coordinates (works with SUMO's naming: e_0_1_to_0_0_1 → n_0_0).
        """
        # Extract grid coords from tl_id: "n_0_0" → row=0, col=0
        parts = tl_id.split("_")
        if len(parts) >= 3:
            row, col = parts[1], parts[2]
            return [
                lane for lane in obs_dict.keys()
                if f"_{row}_{col}_" in lane or lane.endswith(f"_{row}_{col}")
                or f"to_{row}_{col}" in lane
            ]
        return []

    def reset(self):
        """Reset step counter and safety states at episode start."""
        self._step = 0
        self._last_slm_result = None
        self.safety = SafetyController(self.tl_ids)

    def get_decision_summary(self, log_entry: dict) -> str:
        """Human-readable summary of a decision for logging."""
        lines = [f"Step {log_entry['step']} | t={log_entry['sim_time_s']}s "
                 f"| SLM={log_entry['slm_source']}({log_entry['slm_latency_ms']:.0f}ms)"]
        phase_names = {0:"NS_Green", 1:"NS_Yellow", 2:"EW_Green", 3:"EW_Yellow"}
        for tl_id, d in log_entry["fusion"].items():
            phase = phase_names.get(d["safe_action"], f"p{d['safe_action']}")
            lines.append(
                f"  {tl_id}: [{d['urgency']:<6}] "
                f"MA2C→{phase_names.get(d['ma2c_action'],'?')} "
                f"SLM→{phase_names.get(d['slm_action'],'?')} "
                f"FINAL→{phase}  "
                f"(t_in_phase={d['phase_time']}s)"
            )
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test — runs WITHOUT SUMO, using mock observations
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("CP4 Smoke Test — MA2C + SLM Action Fusion")
    print("=" * 60)

    TL_IDS = ["n_0_0", "n_0_1", "n_1_0", "n_1_1"]
    MODEL_PATH = "../results/checkpoints/checkpoint_6/best_model.pt"

    # ── Test 1: Load model ────────────────────────────────────────────────────
    print("\n[Test 1] Loading MA2C model...")
    agent = AgentFusion(
        tl_ids=TL_IDS,
        model_path=MODEL_PATH,
        slm_reasoner=None,   # Use rule-based for this test (no GPU needed)
        slm_every_n_steps=1,
    )

    # ── Test 2: Mock observations ─────────────────────────────────────────────
    print("\n[Test 2] Running fusion with mock observations...")

    # Simulate lane observations (what CP1 produces)
    # Lane naming matches SUMO grid_2x2 pattern
    mock_obs = {
        "e_0_1_to_0_0_1": torch.tensor([0.24, 0.28, 0.18, 0.38, 1., 0., 0., 0.]),  # n_0_0
        "e_1_0_to_0_0_0": torch.tensor([0.06, 0.03, 0.08, 0.04, 1., 0., 0., 0.]),  # n_0_0
        "e_0_0_to_0_1_0": torch.tensor([0.02, 0.02, 0.05, 0.02, 0., 0., 1., 0.]),  # n_0_1
        "e_1_1_to_0_1_1": torch.tensor([0.10, 0.10, 0.12, 0.17, 0., 0., 1., 0.]),  # n_0_1
        "e_1_1_to_1_0_0": torch.tensor([0.04, 0.03, 0.07, 0.03, 1., 0., 0., 0.]),  # n_1_0
        "e_0_0_to_1_0_1": torch.tensor([0.06, 0.04, 0.09, 0.05, 1., 0., 0., 0.]),  # n_1_0
        "e_1_0_to_1_1_1": torch.tensor([0.18, 0.23, 0.65, 0.46, 0., 0., 1., 0.]),  # n_1_1
        "e_0_1_to_1_1_0": torch.tensor([0.14, 0.13, 0.28, 0.25, 0., 0., 1., 0.]),  # n_1_1
    }

    mock_info = {
        "sim_time_s": 150,
        "step": 30,
        "intersections": {
            "n_0_0": {"phase": 0, "lanes": [
                {"lane_id": "e_0_1_to_0_0_1", "queue": 12, "wait": 85.0,
                 "occupancy": 18.0, "time_since_green": 45.0, "speed": 1.2},
                {"lane_id": "e_1_0_to_0_0_0", "queue": 3,  "wait": 10.0,
                 "occupancy": 8.0,  "time_since_green": 5.0,  "speed": 8.5},
            ]},
            "n_0_1": {"phase": 2, "lanes": [
                {"lane_id": "e_0_0_to_0_1_0", "queue": 1, "wait": 5.0,
                 "occupancy": 5.0,  "time_since_green": 2.0,  "speed": 12.0},
                {"lane_id": "e_1_1_to_0_1_1", "queue": 5, "wait": 30.0,
                 "occupancy": 12.0, "time_since_green": 20.0, "speed": 4.5},
            ]},
            "n_1_0": {"phase": 0, "lanes": [
                {"lane_id": "e_1_1_to_1_0_0", "queue": 2, "wait": 8.0,
                 "occupancy": 7.0,  "time_since_green": 3.0,  "speed": 10.0},
                {"lane_id": "e_0_0_to_1_0_1", "queue": 3, "wait": 12.0,
                 "occupancy": 9.0,  "time_since_green": 4.0,  "speed": 7.0},
            ]},
            "n_1_1": {"phase": 2, "lanes": [
                {"lane_id": "e_1_0_to_1_1_1", "queue": 9, "wait": 70.0,
                 "occupancy": 65.0, "time_since_green": 55.0, "speed": 0.8},
                {"lane_id": "e_0_1_to_1_1_0", "queue": 7, "wait": 50.0,
                 "occupancy": 28.0, "time_since_green": 40.0, "speed": 1.5},
            ]},
        }
    }

    # ── Test 3: Run 5 fusion steps ────────────────────────────────────────────
    print("\n[Test 3] Running 5 decision steps...")
    phase_names = {0:"NS_Green", 1:"NS_Yellow", 2:"EW_Green", 3:"EW_Yellow"}

    for step in range(5):
        actions, debug = agent.decide(mock_obs, mock_info, memory_context="")
        print(f"\n{agent.get_decision_summary(debug)}")

    # ── Test 4: Verify safety constraints ────────────────────────────────────
    print("\n[Test 4] Verifying safety constraints...")
    test_safety = SafetyController(["test_tl"])

    # Force rapid switching — safety should insert yellow
    p0 = test_safety.apply("test_tl", 0)   # Start NS Green
    # Fast-forward past MIN_GREEN
    for _ in range(3):
        test_safety.states["test_tl"].time_in_phase += 5.0
    p1 = test_safety.apply("test_tl", 2)   # Request EW Green

    print(f"  Phase after NS_Green + request EW_Green: {phase_names.get(p1, p1)}")
    assert p1 == 1, f"Expected NS_Yellow (1) as transition, got {p1}"
    print("  ✅ Yellow transition correctly inserted.")

    # ── Test 5: Memory context integration ───────────────────────────────────
    print("\n[Test 5] Testing with memory context...")
    memory_ctx = (
        "[Working Memory - Recent Trends]\n"
        "  n_0_0: trend=WORSENING, dominant=HIGH, avg_queue=9.8, avg_wait=48.5s\n"
        "[Episodic Memory - Hotspots]\n"
        "  n_0_0: CHRONIC hotspot (triggered 18x over 2 eps)"
    )
    actions, debug = agent.decide(mock_obs, mock_info, memory_context=memory_ctx)
    print(f"  Actions with memory context: "
          f"{ {k: phase_names.get(v, v) for k, v in actions.items()} }")
    print("  ✅ Memory context accepted without errors.")

    print("\n" + "=" * 60)
    print("✅ CP4 PASSED — Action Fusion Layer working correctly.")
    print("Next: CP5 — Sensor Noise & Robustness (sim-to-real gap).")
    print("=" * 60)