"""
CP7 — Full Agentic Loop + Evaluation (FIXED)
=============================================
Place this file at: src/cp7_agent_loop.py

Fix: agent.decide() now receives real SUMO info dict (actual lane data)
from env.step(), not a stub. Loop restructured to:
  reset → bootstrap_step → [decide(real_info) → accumulate → step] → report

Usage:
    python src/cp7_agent_loop.py --episodes 5
    python src/cp7_agent_loop.py --episodes 10 --noise
    python src/cp7_agent_loop.py --episodes 5 --slm --slm-steps 5
"""

import sys
import json
import time
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field

src_dir = Path(__file__).resolve().parent
repo_root = src_dir.parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from cp1_sumo_env import SumoEnvironment
from cp2_slm_reasoner import SLMReasoner
from cp3_memory import MemoryModule
from cp4_fusion import AgentFusion
from cp5_noise import ObservationAugmentor, NoiseScheduler, NOISE_PROFILES
from cp6_reward import MultiObjectiveReward


# ─────────────────────────────────────────────────────────────────────────────
# Episode result container
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class EpisodeResult:
    episode_id: int
    total_steps: int
    avg_waiting_time: float
    avg_queue_length: float
    total_reward_base: float
    total_reward_shaped: float
    avg_fairness_index: float
    total_co2_grams: float
    total_throughput: float
    noise_profile: str
    slm_calls: int
    slm_avg_latency_ms: float
    duration_s: float

    def to_dict(self) -> dict:
        return self.__dict__

    def summary_line(self) -> str:
        return (
            f"Ep {self.episode_id:>3} | "
            f"wait={self.avg_waiting_time:>6.2f}s | "
            f"queue={self.avg_queue_length:>5.2f} | "
            f"reward={self.total_reward_base:>9.1f} | "
            f"fairness={self.avg_fairness_index:.4f} | "
            f"CO2={self.total_co2_grams:>7.0f}g | "
            f"noise={self.noise_profile}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Main Agentic Controller
# ─────────────────────────────────────────────────────────────────────────────
class AgenticTrafficController:

    def __init__(
        self,
        config_path: str,
        model_path: str,
        use_slm: bool = False,
        use_noise: bool = False,
        total_episodes: int = 10,
        slm_every_n_steps: int = 5,
        results_dir: str = "results/agentic",
    ):
        self.use_slm = use_slm
        self.use_noise = use_noise
        self.total_episodes = total_episodes
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        print("=" * 65)
        print("  Agentic Traffic Controller — Full Pipeline")
        print("=" * 65)
        print(f"  SLM  : {'Phi-3.5 Mini' if use_slm else 'rule-based fallback'}")
        print(f"  Noise: {'curriculum' if use_noise else 'clean'}")
        print(f"  Eps  : {total_episodes}")
        print("=" * 65)

        # CP1: Environment (init only — TL IDs discovered after reset())
        self.env = SumoEnvironment(config_path=config_path, episode_length=720, gui=False)

        # ── Bootstrap reset to trigger TraCI lane discovery ───────────────────
        # reset() calls _discover_lanes_from_traci() which populates tl_ids.
        # We DON'T close after this — the episode loop will call reset() again
        # which handles reconnection cleanly via SUMO's built-in restart.
        print("\n[CP7] Bootstrapping TraCI to discover network topology...")
        _ = self.env.reset()
        tl_ids = self.env.tl_ids
        print(f"[CP7] Discovered {len(tl_ids)} intersections: {tl_ids}")
        # Close cleanly so episode 1's reset() starts fresh
        self.env.close()

          # CP2: SLM — reduce token budget and allow a bit more time per call
        slm = SLMReasoner(use_4bit=True, timeout_s=8.0, max_new_tokens=48) if use_slm \
              else SLMReasoner(fallback_only=True)

        # CP3: Memory
        self.memory = MemoryModule(
            tl_ids=tl_ids, working_window=10,
            memory_save_path=str(self.results_dir / "episodic_memory.json"),
        )

        # CP4: Fusion Agent
        self.agent = AgentFusion(
            tl_ids=tl_ids, model_path=model_path,
            slm_reasoner=slm, slm_every_n_steps=slm_every_n_steps,
        )

        # CP5: Noise
        self.augmentor = ObservationAugmentor()
        self.noise_scheduler = NoiseScheduler(total_episodes=total_episodes)

        # CP6: Multi-objective reward
        self.mo_reward = MultiObjectiveReward()

        self.episode_results: List[EpisodeResult] = []
        print("\n✅ All modules initialized. Starting loop...\n")

    # ── Single episode ────────────────────────────────────────────────────────

    def run_episode(self, episode_id: int) -> EpisodeResult:
        t_start = time.time()

        noise_cfg   = (self.noise_scheduler.get_config(episode_id)
                       if self.use_noise else NOISE_PROFILES["clean"])
        noise_label = noise_cfg.label

        print(f"\n{'─'*65}")
        print(f"Episode {episode_id}/{self.total_episodes} | noise={noise_label}")
        print(f"{'─'*65}")

        # Reset all modules
        obs = self.env.reset()
        self.agent.reset()
        self.augmentor.reset()
        self.mo_reward.reset_episode()

        # Accumulators
        step_waits:  List[float] = []
        step_queues: List[float] = []
        base_reward_total   = 0.0
        shaped_reward_total = 0.0
        slm_calls           = 0
        slm_latencies: List[float] = []

        # ── Bootstrap: one neutral step to get a real info dict ───────────────
        obs, base_rewards, done, info = self.env.step({tl: 0 for tl in self.env.tl_ids})
        step = 1

        # ── Main agentic loop ─────────────────────────────────────────────────
        while not done:

            # CP5 — noise
            noisy_obs = self.augmentor.apply(obs, noise_cfg)
            noisy_obs = self.augmentor.apply_intersection_dropout(
                noisy_obs, self.env.lanes_per_tl, noise_cfg)

            # CP3 — memory context
            memory_context = self.memory.get_slm_context()

            # CP4 — decide using REAL info from previous env.step()
            actions, debug = self.agent.decide(noisy_obs, info, memory_context)

            if debug.get("slm_source") == "slm":
                slm_calls += 1
                slm_latencies.append(debug.get("slm_latency_ms", 0))
                # ── Print raw SLM reasoning for demo / verification ───────────
                last_text = getattr(self.agent.slm, "_last_result_text", None)
                if last_text:
                    print(f"\n{'='*60}")
                    print(f"[SLM REASONING @ step {step}]")
                    print(last_text)
                    print(f"{'='*60}\n")

            # CP6 — shaped reward on current info
            shaped_rewards, _ = self.mo_reward.compute(base_rewards, info)

            # CP3 — update memory with real lane data + urgencies
            urgencies = {
                tl: debug["fusion"][tl]["urgency"]
                for tl in self.env.tl_ids
                if tl in debug.get("fusion", {})
            }
            self.memory.update(info, base_rewards, urgencies)

            # Accumulate metrics from REAL info
            base_reward_total   += sum(base_rewards.values())
            shaped_reward_total += sum(shaped_rewards.values())
            for tl_data in info["intersections"].values():
                for lane in tl_data.get("lanes", []):
                    step_waits.append(lane.get("wait", 0))
                    step_queues.append(lane.get("queue", 0))

            if step % 100 == 0:
                avg_w = np.mean(step_waits[-400:]) if step_waits else 0
                avg_q = np.mean(step_queues[-400:]) if step_queues else 0
                print(f"  Step {step:>4} | avg_wait={avg_w:.2f}s | "
                      f"avg_queue={avg_q:.2f} | reward={base_reward_total:.1f}")

            # CP1 — step with decided actions → NEXT obs + info
            obs, base_rewards, done, info = self.env.step(actions)
            step += 1

        # ── Episode wrap-up ───────────────────────────────────────────────────
        mo_summary = self.mo_reward.episode_summary()
        self.memory.end_episode(
            episode_id=episode_id,
            total_rewards={tl: base_reward_total / max(step, 1)
                           for tl in self.env.tl_ids},
        )

        result = EpisodeResult(
            episode_id=episode_id,
            total_steps=step,
            avg_waiting_time=float(np.mean(step_waits)) if step_waits else 0.0,
            avg_queue_length=float(np.mean(step_queues)) if step_queues else 0.0,
            total_reward_base=base_reward_total,
            total_reward_shaped=shaped_reward_total,
            avg_fairness_index=float(mo_summary["avg_fairness_index"]),
            total_co2_grams=float(mo_summary["total_co2_grams"]),
            total_throughput=float(mo_summary["total_throughput"]),
            noise_profile=noise_label,
            slm_calls=slm_calls,
            slm_avg_latency_ms=float(np.mean(slm_latencies)) if slm_latencies else 0.0,
            duration_s=round(time.time() - t_start, 1),
        )

        print(f"\n  ✅ {result.summary_line()}")
        print(f"     CO2={result.total_co2_grams:.0f}g | "
              f"throughput={result.total_throughput:.0f} | "
              f"slm_calls={result.slm_calls} | time={result.duration_s}s")
        return result

    # ── Full run ──────────────────────────────────────────────────────────────

    def run(self) -> List[EpisodeResult]:
        for ep in range(1, self.total_episodes + 1):
            self.episode_results.append(self.run_episode(ep))
        self.env.close()
        self.memory.save()
        self._save_results()
        self._print_final_report()
        return self.episode_results

    def _save_results(self):
        out = self.results_dir / "agentic_results.json"
        with open(out, "w") as f:
            json.dump([r.to_dict() for r in self.episode_results], f, indent=2, default=str)
        print(f"\n[Results saved to {out}]")

    def _print_final_report(self):
        if not self.episode_results:
            return
        waits  = [r.avg_waiting_time   for r in self.episode_results]
        queues = [r.avg_queue_length   for r in self.episode_results]
        fair   = [r.avg_fairness_index  for r in self.episode_results]
        co2    = [r.total_co2_grams    for r in self.episode_results]
        avg_wait = np.mean(waits)

        baselines = {"Fixed-Time": 87.97, "VAC": 17.07, "MA2C (friend)": 4.75}

        print("\n" + "=" * 65)
        print("  FINAL EVALUATION REPORT — Agentic MA2C + SLM")
        print("=" * 65)
        print(f"\n  {'Method':<22} {'Avg Wait':>10} {'Improvement':>12}")
        print(f"  {'-'*46}")
        for name, bwait in baselines.items():
            imp = (bwait - avg_wait) / bwait * 100
            mark = " ← baseline" if "friend" in name else ""
            print(f"  {name:<22} {bwait:>8.2f}s {imp:>10.1f}%{mark}")
        print(f"  {'Agentic MA2C+SLM':<22} {avg_wait:>8.2f}s {'—':>12}  ← OURS")

        print(f"\n  Multi-Objective Metrics:")
        print(f"  Avg waiting time  : {avg_wait:.4f}s ± {np.std(waits):.4f}s")
        print(f"  Avg queue length  : {np.mean(queues):.4f} vehicles")
        print(f"  Avg fairness index: {np.mean(fair):.4f}  (1.0 = perfect)")
        print(f"  Avg CO2 per ep    : {np.mean(co2):.0f}g")

        if self.use_noise:
            print(f"\n  Noise Robustness:")
            for p in ["clean", "light", "moderate", "heavy", "adversarial"]:
                eps = [r for r in self.episode_results if r.noise_profile == p]
                if eps:
                    print(f"  {p:<14}: avg_wait={np.mean([r.avg_waiting_time for r in eps]):.2f}s")

        print("=" * 65)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes",  type=int,  default=5)
    parser.add_argument("--noise",     action="store_true")
    parser.add_argument("--slm",       action="store_true")
    parser.add_argument("--grid",      type=str,  default="3x3",
                        choices=["2x2", "3x3"],
                        help="Which SUMO grid to use (default: 3x3)")
    parser.add_argument("--config",    type=str,  default=None)
    parser.add_argument("--model",     type=str,  default=None)
    parser.add_argument("--slm-steps", type=int,  default=5)
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    repo_root  = script_dir.parent

    config_path = args.config or str(
        repo_root / "data" / "networks" / f"grid_{args.grid}" / "scenario.sumocfg")
    model_path = args.model or str(
        repo_root / "results" / "checkpoints" / "checkpoint_6" / "best_model.pt")

    print(f"Grid   : {args.grid}")
    print(f"Config : {config_path}")
    print(f"Model  : {model_path}")

    AgenticTrafficController(
        config_path=config_path, model_path=model_path,
        use_slm=args.slm, use_noise=args.noise,
        total_episodes=args.episodes, slm_every_n_steps=args.slm_steps,
        results_dir=str(repo_root / "results" / "agentic"),
    ).run()


if __name__ == "__main__":
    main()