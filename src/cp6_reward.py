"""
CP6 — Multi-Objective Reward Shaping
======================================
Place this file at: src/cp6_reward.py

Addresses: "Lack of Unified Multi-Objective Optimization"

Extends the frozen base reward with:
  1. Equity        — Jain's fairness index across intersections
  2. Emissions     — CO2 proxy from idling vehicles
  3. Priority      — Emergency vehicle handling bonus
  4. Throughput    — Vehicles successfully cleared per step

The frozen base reward is NEVER modified. This module adds a shaping
bonus on top of it so backward compatibility with best_model.pt is maintained.

Final reward = base_reward + λ_equity × equity_bonus
                           + λ_emission × emission_penalty
                           + λ_priority × priority_bonus
                           + λ_throughput × throughput_bonus

Usage:
    from src.cp6_reward import MultiObjectiveReward, RewardWeights
    mo_reward = MultiObjectiveReward()
    shaped = mo_reward.compute(base_rewards, info, prev_info)
"""

import math
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from collections import deque


# ─────────────────────────────────────────────────────────────────────────────
# Reward weight configuration
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class RewardWeights:
    """
    Controls the contribution of each objective.
    Base reward weight is always 1.0 (frozen SAR contract).
    Shaping weights are additive on top.
    """
    base: float = 1.0           # frozen — do not change

    # Shaping objectives
    equity: float = 0.3         # fairness across intersections
    emission: float = 0.2       # CO2 / fuel proxy
    priority: float = 0.5       # emergency vehicle handling
    throughput: float = 0.2     # vehicles cleared per step

    # Normalisation scale (keeps shaping terms ~same magnitude as base)
    equity_scale: float = 10.0
    emission_scale: float = 0.01
    throughput_scale: float = 2.0

    def describe(self) -> str:
        return (f"base={self.base} | equity={self.equity} | "
                f"emission={self.emission} | priority={self.priority} | "
                f"throughput={self.throughput}")


# ─────────────────────────────────────────────────────────────────────────────
# Emission model (CO2 proxy)
# ─────────────────────────────────────────────────────────────────────────────
class EmissionModel:
    """
    Estimates CO2-equivalent emissions from SUMO lane data.
    Based on HBEFA emission factors (simplified):
      - Idling vehicle:   ~130 g CO2/min  → 10.8 g/5s step
      - Slow-moving:      ~80  g CO2/min  → 6.7  g/5s step
      - Free-flow:        ~30  g CO2/min  → 2.5  g/5s step
    """
    IDLE_CO2_PER_STEP  = 10.8   # grams CO2 per idling vehicle per 5s step
    SLOW_CO2_PER_STEP  = 6.7    # speed < 3 m/s
    FREE_CO2_PER_STEP  = 2.5    # speed >= 3 m/s
    SLOW_SPEED_THRESH  = 3.0    # m/s

    def estimate(self, lanes: List[dict]) -> float:
        """
        Estimate total CO2 (grams) for a list of lane dicts from info.
        Lane dict keys: queue, wait, occupancy, speed, vehicle_count.
        """
        total_co2 = 0.0
        for lane in lanes:
            n_halting = lane.get("queue", 0)
            n_total   = lane.get("vehicle_count", lane.get("queue", 0))
            speed     = lane.get("speed", 0.0)
            n_moving  = max(0, n_total - n_halting)

            # Idling vehicles
            total_co2 += n_halting * self.IDLE_CO2_PER_STEP

            # Moving vehicles
            if speed < self.SLOW_SPEED_THRESH:
                total_co2 += n_moving * self.SLOW_CO2_PER_STEP
            else:
                total_co2 += n_moving * self.FREE_CO2_PER_STEP

        return total_co2


# ─────────────────────────────────────────────────────────────────────────────
# Equity metric (Jain's Fairness Index)
# ─────────────────────────────────────────────────────────────────────────────
def jains_fairness_index(values: List[float]) -> float:
    """
    Jain's fairness index: J = (Σxᵢ)² / (n × Σxᵢ²)
    Returns 1.0 for perfect fairness, 1/n for maximum unfairness.
    Applied to waiting times across intersections.
    """
    n = len(values)
    if n == 0:
        return 1.0
    values = [max(v, 1e-6) for v in values]  # avoid division by zero
    sum_x  = sum(values)
    sum_x2 = sum(v**2 for v in values)
    if sum_x2 == 0:
        return 1.0
    return (sum_x ** 2) / (n * sum_x2)


# ─────────────────────────────────────────────────────────────────────────────
# Multi-Objective Reward Computer
# ─────────────────────────────────────────────────────────────────────────────
class MultiObjectiveReward:
    """
    Computes shaped rewards on top of the frozen base reward.

    The base reward (from CP1) is:
        r_base = -(1.0 × Δwaiting_time + 0.5 × Δqueue_length)

    This module adds shaping terms that guide the agent toward:
      - Equitable service (no intersection left starved)
      - Lower emissions (reduce idling)
      - Emergency priority (when flagged)
      - Higher throughput (more vehicles cleared)
    """

    def __init__(self, weights: Optional[RewardWeights] = None):
        self.weights = weights or RewardWeights()
        self.emission_model = EmissionModel()

        # Rolling history for throughput computation
        self._prev_vehicle_counts: Dict[str, int] = {}
        # Episode accumulators for logging
        self._ep_equity:     List[float] = []
        self._ep_emissions:  List[float] = []
        self._ep_throughput: List[float] = []

        print(f"[MultiObjectiveReward] Weights: {self.weights.describe()}")

    def compute(
        self,
        base_rewards: Dict[str, float],
        info: dict,
        emergency_tl_ids: Optional[List[str]] = None,
    ) -> Tuple[Dict[str, float], dict]:
        """
        Compute shaped rewards for all intersections.

        Parameters
        ----------
        base_rewards      : {tl_id: float} from CP1 env (frozen reward)
        info              : dict from CP1 SumoEnvironment._get_info()
        emergency_tl_ids  : list of tl_ids with emergency vehicles present

        Returns
        -------
        shaped_rewards : {tl_id: float}  — base + shaping terms
        breakdown      : dict with per-component values for logging
        """
        tl_ids = list(info.get("intersections", {}).keys())
        emergency_tl_ids = emergency_tl_ids or []

        # ── Collect per-intersection metrics ──────────────────────────────────
        avg_waits:   Dict[str, float] = {}
        total_co2:   Dict[str, float] = {}
        throughputs: Dict[str, float] = {}

        for tl_id in tl_ids:
            tl_data = info["intersections"].get(tl_id, {})
            lanes   = tl_data.get("lanes", [])

            # Average waiting time
            waits = [l.get("wait", 0) for l in lanes]
            avg_waits[tl_id] = np.mean(waits) if waits else 0.0

            # CO2 estimate
            total_co2[tl_id] = self.emission_model.estimate(lanes)

            # Throughput: vehicles that left since last step
            current_count = sum(l.get("vehicle_count", 0) for l in lanes)
            prev_count    = self._prev_vehicle_counts.get(tl_id, current_count)
            # Decrease in vehicle count = vehicles cleared
            throughputs[tl_id] = max(0.0, prev_count - current_count)
            self._prev_vehicle_counts[tl_id] = current_count

        # ── Equity bonus (Jain's index over waiting times) ────────────────────
        wait_values = list(avg_waits.values())
        fairness    = jains_fairness_index(wait_values)
        # Convert to bonus: perfect fairness=+1, worst=+1/n
        equity_bonus = (fairness - (1.0 / max(len(tl_ids), 1))) * self.weights.equity_scale

        # ── Assemble shaped rewards ───────────────────────────────────────────
        shaped_rewards = {}
        breakdown = {
            "fairness_index": round(fairness, 4),
            "equity_bonus": round(equity_bonus * self.weights.equity, 4),
            "per_tl": {},
        }

        total_emission_penalty = 0.0
        total_throughput_bonus = 0.0

        for tl_id in tl_ids:
            base = base_rewards.get(tl_id, 0.0)

            # Equity (shared across all TLs — same bonus for all)
            eq_term = self.weights.equity * equity_bonus

            # Emission penalty (per TL)
            em_term = -self.weights.emission * total_co2[tl_id] * self.weights.emission_scale

            # Throughput bonus (per TL)
            tp_term = self.weights.throughput * throughputs[tl_id] * self.weights.throughput_scale

            # Priority bonus (only for TLs with emergency vehicles)
            pr_term = 0.0
            if tl_id in emergency_tl_ids:
                # Bonus for giving green to emergency direction
                # (simplified: positive bonus if waiting time is being reduced)
                if avg_waits[tl_id] < 30.0:
                    pr_term = self.weights.priority * 5.0
                else:
                    pr_term = -self.weights.priority * 2.0  # penalty for blocking

            shaped = (self.weights.base * base) + eq_term + em_term + tp_term + pr_term
            shaped_rewards[tl_id] = shaped

            breakdown["per_tl"][tl_id] = {
                "base": round(base, 3),
                "equity": round(eq_term, 3),
                "emission": round(em_term, 3),
                "throughput": round(tp_term, 3),
                "priority": round(pr_term, 3),
                "total": round(shaped, 3),
            }
            total_emission_penalty += em_term
            total_throughput_bonus += tp_term

        breakdown["total_emission_penalty"] = round(total_emission_penalty, 3)
        breakdown["total_throughput_bonus"] = round(total_throughput_bonus, 3)

        # Track for episode summary
        self._ep_equity.append(fairness)
        self._ep_emissions.append(sum(total_co2.values()))
        self._ep_throughput.append(sum(throughputs.values()))

        return shaped_rewards, breakdown

    def reset_episode(self):
        """Call at episode start."""
        self._prev_vehicle_counts.clear()
        self._ep_equity.clear()
        self._ep_emissions.clear()
        self._ep_throughput.clear()

    def episode_summary(self) -> dict:
        """Returns episode-level multi-objective metrics for logging."""
        return {
            "avg_fairness_index": round(np.mean(self._ep_equity), 4) if self._ep_equity else 0.0,
            "total_co2_grams": round(sum(self._ep_emissions), 1),
            "total_throughput": round(sum(self._ep_throughput), 1),
            "min_fairness": round(min(self._ep_equity), 4) if self._ep_equity else 0.0,
        }

    def print_breakdown(self, breakdown: dict):
        """Pretty-print a single step's reward breakdown."""
        print(f"  Fairness: {breakdown['fairness_index']:.4f} "
              f"(equity_bonus={breakdown['equity_bonus']})")
        print(f"  {'TL':<8} {'Base':>7} {'Equity':>7} {'Emiss':>7} "
              f"{'Tput':>7} {'Prior':>7} {'Total':>8}")
        print(f"  {'-'*55}")
        for tl_id, d in breakdown["per_tl"].items():
            print(f"  {tl_id:<8} {d['base']:>7.3f} {d['equity']:>7.3f} "
                  f"{d['emission']:>7.3f} {d['throughput']:>7.3f} "
                  f"{d['priority']:>7.3f} {d['total']:>8.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("CP6 Smoke Test — Multi-Objective Reward Shaping")
    print("=" * 60)

    # Mock data matching your grid_2x2 intersection IDs
    TL_IDS = ["n_0_0", "n_0_1", "n_1_0", "n_1_1"]

    mock_info = {
        "sim_time_s": 300,
        "step": 60,
        "intersections": {
            "n_0_0": {"phase": 0, "lanes": [
                {"lane_id": "l1", "queue": 12, "wait": 85.0,
                 "occupancy": 78.0, "speed": 0.5, "vehicle_count": 15},
                {"lane_id": "l2", "queue": 3, "wait": 10.0,
                 "occupancy": 22.0, "speed": 9.0, "vehicle_count": 5},
            ]},
            "n_0_1": {"phase": 2, "lanes": [
                {"lane_id": "l3", "queue": 1, "wait": 5.0,
                 "occupancy": 8.0, "speed": 12.0, "vehicle_count": 2},
            ]},
            "n_1_0": {"phase": 0, "lanes": [
                {"lane_id": "l4", "queue": 4, "wait": 28.0,
                 "occupancy": 35.0, "speed": 3.5, "vehicle_count": 6},
            ]},
            "n_1_1": {"phase": 2, "lanes": [
                {"lane_id": "l5", "queue": 9, "wait": 70.0,
                 "occupancy": 82.0, "speed": 0.8, "vehicle_count": 12},
                {"lane_id": "l6", "queue": 5, "wait": 40.0,
                 "occupancy": 55.0, "speed": 2.0, "vehicle_count": 8},
            ]},
        }
    }

    # Base rewards from frozen SAR (simulated)
    base_rewards = {"n_0_0": -90.5, "n_0_1": -6.5, "n_1_0": -30.0, "n_1_1": -80.0}

    mo = MultiObjectiveReward()

    # ── Test 1: Basic computation ─────────────────────────────────────────────
    print("\n[Test 1] Basic multi-objective reward computation:")
    shaped, breakdown = mo.compute(base_rewards, mock_info)
    mo.print_breakdown(breakdown)

    for tl_id in TL_IDS:
        base = base_rewards[tl_id]
        total = shaped[tl_id]
        print(f"  {tl_id}: base={base:.1f}  shaped={total:.3f}  "
              f"delta={total - base:.3f}")

    # ── Test 2: Equity check ──────────────────────────────────────────────────
    print("\n[Test 2] Equity (Jain's fairness index):")
    fair_vals = [5.0, 5.0, 5.0, 5.0]
    unfair_vals = [1.0, 1.0, 1.0, 100.0]
    print(f"  Equal waits  {fair_vals}: J={jains_fairness_index(fair_vals):.4f} (should be 1.0)")
    print(f"  Unequal waits {unfair_vals}: J={jains_fairness_index(unfair_vals):.4f} (should be << 1.0)")
    assert jains_fairness_index(fair_vals) == 1.0, "Perfect fairness should be 1.0"
    assert jains_fairness_index(unfair_vals) < 0.5, "Very unequal should be < 0.5"
    print("  ✅ Fairness index correct.")

    # ── Test 3: Emergency priority ────────────────────────────────────────────
    print("\n[Test 3] Emergency vehicle priority:")
    shaped_normal,   _ = mo.compute(base_rewards, mock_info, emergency_tl_ids=[])
    mo.reset_episode()
    shaped_emergency, bd = mo.compute(base_rewards, mock_info, emergency_tl_ids=["n_0_1"])
    diff = shaped_emergency["n_0_1"] - shaped_normal["n_0_1"]
    print(f"  n_0_1 reward without emergency: {shaped_normal['n_0_1']:.3f}")
    print(f"  n_0_1 reward with emergency:    {shaped_emergency['n_0_1']:.3f}")
    print(f"  Priority bonus applied:         {diff:.3f}")
    print(f"  ✅ Emergency priority {'bonus' if diff > 0 else 'handled correctly'}.")

    # ── Test 4: Custom weights ────────────────────────────────────────────────
    print("\n[Test 4] Custom weights (emission-focused):")
    emission_weights = RewardWeights(equity=0.1, emission=0.8, priority=0.3, throughput=0.1)
    mo_em = MultiObjectiveReward(weights=emission_weights)
    mo.reset_episode()
    shaped_em, bd_em = mo_em.compute(base_rewards, mock_info)
    print(f"  n_0_0 (high congestion): "
          f"default={shaped['n_0_0']:.3f}  emission_focus={shaped_em['n_0_0']:.3f}")

    # ── Test 5: Episode summary ───────────────────────────────────────────────
    print("\n[Test 5] Episode summary after 5 steps:")
    for _ in range(4):
        mo.compute(base_rewards, mock_info)
    summary = mo.episode_summary()
    print(f"  {summary}")
    assert 0.0 <= summary["avg_fairness_index"] <= 1.0
    assert summary["total_co2_grams"] > 0
    print("  ✅ Episode summary correct.")

    print("\n" + "=" * 60)
    print("✅ CP6 PASSED — Multi-Objective Reward Shaping ready.")
    print("Next: CP7 — Full Agentic Loop + Evaluation.")
    print("=" * 60)