"""
CP5 — Sensor Noise & Robustness (Sim-to-Real Gap)
===================================================
Place this file at: src/cp5_noise.py

Addresses research gaps:
  - Sim-to-Real Transfer Degradation
  - Unrealistic Sensing & Communication Assumptions

This module provides:
  1. NoiseScheduler  — curriculum noise (starts clean, gets noisier over training)
  2. ObservationAugmentor — applies realistic sensor faults to obs tensors
  3. RobustnessEvaluator — benchmarks agent under various noise conditions
  4. NoiseConfig profiles — predefined real-world noise scenarios

Usage:
    from src.cp5_noise import NoiseScheduler, ObservationAugmentor, NOISE_PROFILES
    scheduler = NoiseScheduler(total_episodes=100)
    augmentor = ObservationAugmentor()
    noisy_obs = augmentor.apply(obs_dict, scheduler.get_config(episode))
"""

import random
import numpy as np
import torch
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import json


# ─────────────────────────────────────────────────────────────────────────────
# Noise Configuration (extends CP1's NoiseConfig with more detail)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class NoiseConfig:
    """
    Full noise configuration for one training phase.
    Each field maps to a real-world sensor failure mode.
    """
    enabled: bool = False

    # Gaussian sensor noise (models calibration drift)
    queue_sigma: float = 0.0        # vehicles (raw, before normalisation)
    wait_sigma: float = 0.0         # seconds
    occupancy_sigma: float = 0.0    # percentage points

    # Dropout (models sensor failure / occlusion)
    lane_dropout_prob: float = 0.0       # per-lane observation zeroed out
    intersection_dropout_prob: float = 0.0  # entire intersection blacked out

    # Packet loss (models intermittent connectivity)
    packet_loss_prob: float = 0.0    # obs replaced with last known value

    # Quantisation noise (models low-resolution sensors)
    queue_quantise: int = 0          # round queue to nearest N (0=off)

    # Bias (models systematic sensor miscalibration)
    queue_bias: float = 0.0          # constant offset added to queue
    wait_bias: float = 0.0           # constant offset added to wait

    label: str = "clean"


# ─────────────────────────────────────────────────────────────────────────────
# Predefined noise profiles (real-world scenarios)
# ─────────────────────────────────────────────────────────────────────────────
NOISE_PROFILES: Dict[str, NoiseConfig] = {
    "clean": NoiseConfig(enabled=False, label="clean"),

    "light": NoiseConfig(
        enabled=True,
        queue_sigma=0.5, wait_sigma=2.0, occupancy_sigma=1.5,
        lane_dropout_prob=0.02,
        label="light",
    ),

    "moderate": NoiseConfig(
        enabled=True,
        queue_sigma=1.5, wait_sigma=8.0, occupancy_sigma=5.0,
        lane_dropout_prob=0.05, intersection_dropout_prob=0.01,
        packet_loss_prob=0.03,
        queue_quantise=2,
        label="moderate",
    ),

    "heavy": NoiseConfig(
        enabled=True,
        queue_sigma=3.0, wait_sigma=20.0, occupancy_sigma=12.0,
        lane_dropout_prob=0.12, intersection_dropout_prob=0.04,
        packet_loss_prob=0.08,
        queue_quantise=5,
        queue_bias=1.0, wait_bias=5.0,
        label="heavy",
    ),

    "adversarial": NoiseConfig(
        enabled=True,
        queue_sigma=5.0, wait_sigma=40.0, occupancy_sigma=20.0,
        lane_dropout_prob=0.20, intersection_dropout_prob=0.10,
        packet_loss_prob=0.15,
        queue_quantise=5,
        queue_bias=2.0, wait_bias=10.0,
        label="adversarial",
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# Curriculum Noise Scheduler
# ─────────────────────────────────────────────────────────────────────────────
class NoiseScheduler:
    """
    Gradually introduces noise over training using curriculum learning.

    Schedule (fraction of total_episodes):
      0%  – 30%  : clean          (agent learns stable policy first)
      30% – 55%  : light noise    (mild sensor drift)
      55% – 75%  : moderate noise (realistic urban sensors)
      75% – 90%  : heavy noise    (degraded infrastructure)
      90% – 100% : adversarial    (stress test)

    This curriculum approach prevents the agent from becoming
    noise-dependent too early and ensures stable convergence.
    """

    SCHEDULE = [
        (0.00, "clean"),
        (0.30, "light"),
        (0.55, "moderate"),
        (0.75, "heavy"),
        (0.90, "adversarial"),
    ]

    def __init__(self, total_episodes: int = 100):
        self.total_episodes = total_episodes
        self._current_label = "clean"

    def get_config(self, episode: int) -> NoiseConfig:
        """Returns the NoiseConfig appropriate for the current episode."""
        frac = episode / max(self.total_episodes, 1)
        label = "clean"
        for threshold, lbl in self.SCHEDULE:
            if frac >= threshold:
                label = lbl
        self._current_label = label
        return NOISE_PROFILES[label]

    @property
    def current_label(self) -> str:
        return self._current_label

    def get_progress_string(self, episode: int) -> str:
        frac = episode / max(self.total_episodes, 1)
        return (f"Episode {episode}/{self.total_episodes} "
                f"({frac*100:.0f}%) — noise: {self._current_label}")


# ─────────────────────────────────────────────────────────────────────────────
# Observation Augmentor — applies noise to CP1 tensor observations
# ─────────────────────────────────────────────────────────────────────────────
class ObservationAugmentor:
    """
    Applies NoiseConfig to a {lane_id: Tensor[8]} observation dict.
    Designed to be inserted between CP1's env.step() and CP4's agent.decide().

    State vector layout (from sar_config_FROZEN.json):
      [0] queue_length    (normalised 0-1, raw max=50)
      [1] waiting_time    (normalised 0-1, raw max=300)
      [2] occupancy       (normalised 0-1, raw max=100)
      [3] time_since_green (normalised 0-1, raw max=120)
      [4-7] phase one-hot  (do NOT corrupt these)
    """

    # Normalisation constants (must match CP1 SAR contract)
    MAX_QUEUE = 50.0
    MAX_WAIT  = 300.0
    MAX_OCC   = 100.0

    def __init__(self):
        # Last-known-good cache for packet-loss simulation
        self._last_known: Dict[str, torch.Tensor] = {}

    def apply(
        self,
        obs_dict: Dict[str, torch.Tensor],
        config: NoiseConfig,
    ) -> Dict[str, torch.Tensor]:
        """
        Apply noise config to all lane observations.
        Phase one-hot indices [4:8] are never corrupted.
        Returns a new dict — original obs_dict is not modified.
        """
        if not config.enabled:
            self._last_known.update(obs_dict)
            return obs_dict

        noisy = {}
        for lane_id, obs in obs_dict.items():
            noisy[lane_id] = self._corrupt_lane(lane_id, obs.clone(), config)
            # Update last-known-good only if not dropped
            if not torch.all(noisy[lane_id][:4] == 0):
                self._last_known[lane_id] = obs.clone()

        return noisy

    def _corrupt_lane(
        self,
        lane_id: str,
        obs: torch.Tensor,
        cfg: NoiseConfig,
    ) -> torch.Tensor:
        """Apply all noise types to a single lane tensor."""

        # ── Packet loss: return last known value ──────────────────────────────
        if cfg.packet_loss_prob > 0 and random.random() < cfg.packet_loss_prob:
            if lane_id in self._last_known:
                return self._last_known[lane_id].clone()
            # No cached value yet — return zeros for traffic fields
            obs[:4] = 0.0
            return obs

        # ── Full lane dropout ─────────────────────────────────────────────────
        if cfg.lane_dropout_prob > 0 and random.random() < cfg.lane_dropout_prob:
            obs[:4] = 0.0
            return obs

        # ── Gaussian noise on raw values, then re-normalise ───────────────────
        if cfg.queue_sigma > 0:
            raw_q = obs[0].item() * self.MAX_QUEUE
            raw_q = max(0.0, raw_q + random.gauss(0, cfg.queue_sigma) + cfg.queue_bias)
            if cfg.queue_quantise > 0:
                raw_q = round(raw_q / cfg.queue_quantise) * cfg.queue_quantise
            obs[0] = torch.tensor(min(raw_q, self.MAX_QUEUE) / self.MAX_QUEUE)

        if cfg.wait_sigma > 0:
            raw_w = obs[1].item() * self.MAX_WAIT
            raw_w = max(0.0, raw_w + random.gauss(0, cfg.wait_sigma) + cfg.wait_bias)
            obs[1] = torch.tensor(min(raw_w, self.MAX_WAIT) / self.MAX_WAIT)

        if cfg.occupancy_sigma > 0:
            raw_o = obs[2].item() * self.MAX_OCC
            raw_o = max(0.0, min(100.0, raw_o + random.gauss(0, cfg.occupancy_sigma)))
            obs[2] = torch.tensor(raw_o / self.MAX_OCC)

        return obs

    def apply_intersection_dropout(
        self,
        obs_dict: Dict[str, torch.Tensor],
        lanes_per_tl: Dict[str, List[str]],
        config: NoiseConfig,
    ) -> Dict[str, torch.Tensor]:
        """
        Apply intersection-level dropout (entire TL goes dark).
        Call this after apply() for full noise simulation.
        """
        if not config.enabled or config.intersection_dropout_prob == 0:
            return obs_dict

        noisy = dict(obs_dict)
        for tl_id, lanes in lanes_per_tl.items():
            if random.random() < config.intersection_dropout_prob:
                for lane_id in lanes:
                    if lane_id in noisy:
                        t = noisy[lane_id].clone()
                        t[:4] = 0.0
                        noisy[lane_id] = t
        return noisy

    def reset(self):
        """Clear last-known cache at episode start."""
        self._last_known.clear()


# ─────────────────────────────────────────────────────────────────────────────
# Robustness Evaluator — benchmarks agent under noise
# ─────────────────────────────────────────────────────────────────────────────
class RobustnessEvaluator:
    """
    Runs the fusion agent on mock observations under each noise profile
    and computes a robustness score.

    Used in CP7's evaluation phase to report sim-to-real robustness.
    """

    def __init__(self, tl_ids: List[str], n_trials: int = 100):
        self.tl_ids = tl_ids
        self.n_trials = n_trials
        self.augmentor = ObservationAugmentor()

    def evaluate(
        self,
        agent,           # AgentFusion instance from CP4
        clean_obs: Dict[str, torch.Tensor],
        mock_info: dict,
    ) -> Dict[str, dict]:
        """
        For each noise profile, run n_trials decisions and measure:
          - action_consistency  : % of trials matching clean action
          - urgency_consistency : % of trials matching clean urgency
          - mean_obs_corruption : avg L2 distance from clean obs
        """
        # Get clean baseline
        agent.reset()
        clean_actions, _ = agent.decide(clean_obs, mock_info, "")
        results = {}

        for profile_name, config in NOISE_PROFILES.items():
            consistent_actions = 0
            obs_distances = []

            for _ in range(self.n_trials):
                self.augmentor.reset()
                noisy_obs = self.augmentor.apply(clean_obs, config)
                agent.reset()
                noisy_actions, _ = agent.decide(noisy_obs, mock_info, "")

                # Action consistency
                matches = sum(
                    1 for tl in self.tl_ids
                    if noisy_actions.get(tl) == clean_actions.get(tl)
                )
                consistent_actions += matches / max(len(self.tl_ids), 1)

                # Obs corruption magnitude
                for lane_id in clean_obs:
                    if lane_id in noisy_obs:
                        d = torch.norm(clean_obs[lane_id][:4] -
                                       noisy_obs[lane_id][:4]).item()
                        obs_distances.append(d)

            consistency = consistent_actions / self.n_trials
            avg_dist = np.mean(obs_distances) if obs_distances else 0.0

            results[profile_name] = {
                "action_consistency": round(consistency, 3),
                "mean_obs_corruption": round(avg_dist, 4),
                "robustness_score": round(consistency * (1 - min(avg_dist, 1.0)), 3),
            }

        return results

    @staticmethod
    def print_report(results: Dict[str, dict]):
        print("\n" + "=" * 55)
        print(f"{'Noise Profile':<14} {'Consistency':>12} {'Obs Dist':>10} {'Score':>8}")
        print("-" * 55)
        for profile, metrics in results.items():
            print(
                f"{profile:<14} "
                f"{metrics['action_consistency']:>11.1%} "
                f"{metrics['mean_obs_corruption']:>10.4f} "
                f"{metrics['robustness_score']:>8.3f}"
            )
        print("=" * 55)
        scores = [m["robustness_score"] for m in results.values()]
        print(f"Overall robustness index: {np.mean(scores):.3f} / 1.000")


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from cp4_fusion import AgentFusion

    print("=" * 60)
    print("CP5 Smoke Test — Sensor Noise & Robustness")
    print("=" * 60)

    TL_IDS = ["n_0_0", "n_0_1", "n_1_0", "n_1_1"]

    # ── Test 1: Noise Scheduler curriculum ───────────────────────────────────
    print("\n[Test 1] Noise curriculum schedule (100 episodes):")
    scheduler = NoiseScheduler(total_episodes=100)
    shown = set()
    for ep in range(101):
        cfg = scheduler.get_config(ep)
        if cfg.label not in shown:
            print(f"  Episode {ep:>3}: → {cfg.label}")
            shown.add(cfg.label)

    # ── Test 2: ObservationAugmentor ─────────────────────────────────────────
    print("\n[Test 2] Observation augmentation per noise profile:")
    augmentor = ObservationAugmentor()

    clean_obs = {
        "e_0_1_to_0_0_1": torch.tensor([0.24, 0.28, 0.18, 0.38, 1., 0., 0., 0.]),
        "e_1_0_to_0_0_0": torch.tensor([0.06, 0.03, 0.08, 0.04, 1., 0., 0., 0.]),
        "e_0_0_to_0_1_0": torch.tensor([0.02, 0.02, 0.05, 0.02, 0., 0., 1., 0.]),
        "e_1_1_to_0_1_1": torch.tensor([0.10, 0.10, 0.12, 0.17, 0., 0., 1., 0.]),
        "e_1_1_to_1_0_0": torch.tensor([0.04, 0.03, 0.07, 0.03, 1., 0., 0., 0.]),
        "e_0_0_to_1_0_1": torch.tensor([0.06, 0.04, 0.09, 0.05, 1., 0., 0., 0.]),
        "e_1_0_to_1_1_1": torch.tensor([0.18, 0.23, 0.65, 0.46, 0., 0., 1., 0.]),
        "e_0_1_to_1_1_0": torch.tensor([0.14, 0.13, 0.28, 0.25, 0., 0., 1., 0.]),
    }

    sample_lane = "e_0_1_to_0_0_1"
    print(f"  Clean obs [{sample_lane}]: {clean_obs[sample_lane][:4].numpy().round(3)}")

    for name, config in NOISE_PROFILES.items():
        augmentor.reset()
        noisy = augmentor.apply(clean_obs, config)
        dist = torch.norm(clean_obs[sample_lane][:4] - noisy[sample_lane][:4]).item()
        phase_intact = torch.equal(clean_obs[sample_lane][4:], noisy[sample_lane][4:])
        print(f"  [{name:<12}] corrupted: {noisy[sample_lane][:4].numpy().round(3)} "
              f"| dist={dist:.4f} | phase_ok={phase_intact}")

    assert all(
        torch.equal(clean_obs[l][4:], augmentor.apply(clean_obs, NOISE_PROFILES["adversarial"])[l][4:])
        for l in clean_obs
    ), "Phase one-hot should never be corrupted!"
    print("  ✅ Phase one-hot preserved under all noise profiles.")

    # ── Test 3: Robustness evaluation ────────────────────────────────────────
    print("\n[Test 3] Running robustness evaluation...")
    MODEL_PATH = "../results/checkpoints/checkpoint_6/best_model.pt"
    agent = AgentFusion(tl_ids=TL_IDS, model_path=MODEL_PATH, slm_reasoner=None)

    mock_info = {
        "sim_time_s": 150, "step": 30,
        "intersections": {
            "n_0_0": {"phase": 0, "lanes": [
                {"lane_id": "e_0_1_to_0_0_1", "queue": 12, "wait": 85.0,
                 "occupancy": 18.0, "time_since_green": 45.0, "speed": 1.2}
            ]},
            "n_0_1": {"phase": 2, "lanes": [
                {"lane_id": "e_0_0_to_0_1_0", "queue": 1, "wait": 5.0,
                 "occupancy": 5.0, "time_since_green": 2.0, "speed": 12.0}
            ]},
            "n_1_0": {"phase": 0, "lanes": [
                {"lane_id": "e_1_1_to_1_0_0", "queue": 2, "wait": 8.0,
                 "occupancy": 7.0, "time_since_green": 3.0, "speed": 10.0}
            ]},
            "n_1_1": {"phase": 2, "lanes": [
                {"lane_id": "e_1_0_to_1_1_1", "queue": 9, "wait": 70.0,
                 "occupancy": 65.0, "time_since_green": 55.0, "speed": 0.8}
            ]},
        }
    }

    evaluator = RobustnessEvaluator(tl_ids=TL_IDS, n_trials=50)
    results = evaluator.evaluate(agent, clean_obs, mock_info)
    RobustnessEvaluator.print_report(results)

    # Verify clean profile has perfect consistency
    assert results["clean"]["action_consistency"] == 1.0, \
        "Clean profile should have 100% consistency!"
    print("✅ Clean profile consistency: 100%")

    # ── Test 4: Curriculum integration check ─────────────────────────────────
    print("\n[Test 4] Curriculum + augmentor integration:")
    scheduler2 = NoiseScheduler(total_episodes=100)
    for ep in [0, 35, 60, 80, 95]:
        cfg = scheduler2.get_config(ep)
        augmentor.reset()
        noisy = augmentor.apply(clean_obs, cfg)
        dist = np.mean([
            torch.norm(clean_obs[l][:4] - noisy[l][:4]).item()
            for l in clean_obs
        ])
        print(f"  Episode {ep:>3}: profile={cfg.label:<12} avg_obs_dist={dist:.4f}")

    print("\n" + "=" * 60)
    print("✅ CP5 PASSED — Sensor Noise & Robustness module ready.")
    print("Next: CP6 — Multi-Objective Reward Shaping.")
    print("=" * 60)