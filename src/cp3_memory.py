"""
CP3 — Memory Module (Episodic + Working Memory)
================================================
Place this file at: src/cp3_memory.py

Gives the agentic traffic controller persistent memory across steps and
episodes. Two memory layers:

  WorkingMemory   — sliding window of recent N steps (cleared each episode)
  EpisodicMemory  — cross-episode pattern storage (persists across episodes)

The module produces a compact natural-language summary fed to CP2's SLM
as the `memory_context` parameter, enabling reasoning like:
  "n_0_0 has been a recurring hotspot for the last 3 episodes at t~300s"

Usage:
    from src.cp3_memory import MemoryModule
    memory = MemoryModule(tl_ids=env.tl_ids)
    memory.update(info, rewards, urgencies)
    context_str = memory.get_slm_context()
"""

import time
import json
import math
from collections import deque, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Deque
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Data containers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class StepSnapshot:
    """One timestep of traffic state — stored in working memory."""
    sim_time_s: float
    step: int
    per_tl: Dict[str, dict]    # {tl_id: {queue, wait, occ, urgency, reward}}

    def to_summary(self) -> str:
        parts = [f"t={self.sim_time_s:.0f}s:"]
        for tl_id, d in self.per_tl.items():
            parts.append(
                f"  {tl_id} q={d.get('queue',0):.0f} "
                f"w={d.get('wait',0):.0f}s "
                f"[{d.get('urgency','?')}]"
            )
        return "\n".join(parts)


@dataclass
class HotspotRecord:
    """Tracks a recurring congestion hotspot across episodes."""
    tl_id: str
    trigger_count: int = 0          # how many times HIGH urgency triggered
    total_episodes_seen: int = 0
    avg_queue: float = 0.0
    avg_wait: float = 0.0
    peak_sim_times: List[float] = field(default_factory=list)  # when it happens
    last_episode: int = -1


# ─────────────────────────────────────────────────────────────────────────────
# Working Memory — short-term, per-episode sliding window
# ─────────────────────────────────────────────────────────────────────────────

class WorkingMemory:
    """
    Stores the last `window` steps of traffic state within the current episode.
    Provides summaries of recent trends (improving/worsening/stable).
    """

    def __init__(self, tl_ids: List[str], window: int = 10):
        self.tl_ids = tl_ids
        self.window = window
        self._buffer: Deque[StepSnapshot] = deque(maxlen=window)
        # Per-TL metric history for trend detection
        self._queue_history: Dict[str, Deque[float]] = {
            tl: deque(maxlen=window) for tl in tl_ids
        }
        self._wait_history: Dict[str, Deque[float]] = {
            tl: deque(maxlen=window) for tl in tl_ids
        }
        self._urgency_counts: Dict[str, Dict[str, int]] = {
            tl: {"LOW": 0, "MEDIUM": 0, "HIGH": 0} for tl in tl_ids
        }

    def update(
        self,
        info: dict,
        rewards: Dict[str, float],
        urgencies: Dict[str, str],
    ):
        """Add a new timestep snapshot to working memory."""
        per_tl = {}
        for tl_id in self.tl_ids:
            tl_data = info.get("intersections", {}).get(tl_id, {})
            lanes = tl_data.get("lanes", [])

            max_q = max((l.get("queue", 0) for l in lanes), default=0.0)
            max_w = max((l.get("wait", 0) for l in lanes), default=0.0)
            avg_o = (sum(l.get("occupancy", 0) for l in lanes) /
                     max(len(lanes), 1))
            urg = urgencies.get(tl_id, "LOW")

            per_tl[tl_id] = {
                "queue": max_q, "wait": max_w,
                "occupancy": avg_o, "urgency": urg,
                "reward": rewards.get(tl_id, 0.0),
            }

            self._queue_history[tl_id].append(max_q)
            self._wait_history[tl_id].append(max_w)
            if urg in self._urgency_counts[tl_id]:
                self._urgency_counts[tl_id][urg] += 1

        snapshot = StepSnapshot(
            sim_time_s=info.get("sim_time_s", 0),
            step=info.get("step", 0),
            per_tl=per_tl,
        )
        self._buffer.append(snapshot)

    def get_trend(self, tl_id: str) -> str:
        """Returns 'WORSENING', 'IMPROVING', or 'STABLE' based on recent history."""
        q_hist = list(self._queue_history.get(tl_id, []))
        if len(q_hist) < 3:
            return "STABLE"
        # Compare last 3 vs first 3 in window
        recent = np.mean(q_hist[-3:])
        older  = np.mean(q_hist[:3])
        delta  = recent - older
        if delta > 2.0:
            return "WORSENING"
        elif delta < -2.0:
            return "IMPROVING"
        return "STABLE"

    def get_dominant_urgency(self, tl_id: str) -> str:
        """Returns the most frequent urgency level in recent history."""
        counts = self._urgency_counts.get(tl_id, {})
        if not any(counts.values()):
            return "LOW"
        return max(counts, key=counts.get)

    def get_context_string(self) -> str:
        """Compact string summary for SLM prompt injection."""
        if not self._buffer:
            return ""

        lines = ["[Working Memory - Recent Trends]"]
        for tl_id in self.tl_ids:
            trend = self.get_trend(tl_id)
            dom_urg = self.get_dominant_urgency(tl_id)
            q_hist = list(self._queue_history.get(tl_id, []))
            w_hist = list(self._wait_history.get(tl_id, []))
            avg_q = np.mean(q_hist) if q_hist else 0.0
            avg_w = np.mean(w_hist) if w_hist else 0.0
            lines.append(
                f"  {tl_id}: trend={trend}, "
                f"dominant={dom_urg}, "
                f"avg_queue={avg_q:.1f}, avg_wait={avg_w:.1f}s"
            )
        return "\n".join(lines)

    def reset(self):
        """Clear at episode start."""
        self._buffer.clear()
        for tl in self.tl_ids:
            self._queue_history[tl].clear()
            self._wait_history[tl].clear()
            self._urgency_counts[tl] = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}


# ─────────────────────────────────────────────────────────────────────────────
# Episodic Memory — long-term, cross-episode pattern storage
# ─────────────────────────────────────────────────────────────────────────────

class EpisodicMemory:
    """
    Stores cross-episode patterns: hotspots, average performance, anomalies.
    Persists to disk so memory survives between training runs.
    """

    def __init__(
        self,
        tl_ids: List[str],
        save_path: Optional[str] = "results/memory/episodic_memory.json",
        max_episodes: int = 500,
    ):
        self.tl_ids = tl_ids
        self.save_path = Path(save_path) if save_path else None
        self.max_episodes = max_episodes

        # Hotspot tracking per TL
        self.hotspots: Dict[str, HotspotRecord] = {
            tl: HotspotRecord(tl_id=tl) for tl in tl_ids
        }
        # Per-episode performance log
        self.episode_log: List[dict] = []
        self.episode_count: int = 0

        # Load from disk if available
        if self.save_path and self.save_path.exists():
            self._load()

    def record_episode(
        self,
        episode_id: int,
        total_rewards: Dict[str, float],
        avg_wait: Dict[str, float],
        avg_queue: Dict[str, float],
        high_urgency_counts: Dict[str, int],
        episode_length: int,
    ):
        """
        Called at end of each episode to update episodic memory.
        """
        self.episode_count = episode_id

        # Update hotspot records
        for tl_id in self.tl_ids:
            record = self.hotspots[tl_id]
            record.total_episodes_seen += 1
            count = high_urgency_counts.get(tl_id, 0)
            if count > 0:
                record.trigger_count += count
                record.last_episode = episode_id
                # Running average
                n = record.total_episodes_seen
                record.avg_queue = (record.avg_queue * (n-1) +
                                    avg_queue.get(tl_id, 0)) / n
                record.avg_wait  = (record.avg_wait  * (n-1) +
                                    avg_wait.get(tl_id, 0)) / n

        # Log episode summary
        entry = {
            "episode": episode_id,
            "total_reward": sum(total_rewards.values()),
            "avg_wait": {k: round(v, 2) for k, v in avg_wait.items()},
            "avg_queue": {k: round(v, 2) for k, v in avg_queue.items()},
            "high_urgency_counts": high_urgency_counts,
        }
        self.episode_log.append(entry)

        # Keep only last max_episodes
        if len(self.episode_log) > self.max_episodes:
            self.episode_log = self.episode_log[-self.max_episodes:]

        # Auto-save every 10 episodes
        if episode_id % 10 == 0:
            self._save()

    def get_hotspot_summary(self) -> str:
        """Returns a natural-language summary of persistent hotspots."""
        if self.episode_count == 0:
            return ""

        lines = ["[Episodic Memory - Hotspots]"]
        for tl_id, record in self.hotspots.items():
            if record.trigger_count == 0:
                continue
            freq = record.trigger_count / max(record.total_episodes_seen, 1)
            severity = "CHRONIC" if freq > 0.5 else "OCCASIONAL"
            lines.append(
                f"  {tl_id}: {severity} hotspot "
                f"(triggered {record.trigger_count}x over {record.total_episodes_seen} eps, "
                f"avg_queue={record.avg_queue:.1f}, avg_wait={record.avg_wait:.1f}s)"
            )

        if len(lines) == 1:
            return ""   # No hotspots recorded yet
        return "\n".join(lines)

    def get_recent_performance(self, n: int = 5) -> str:
        """Summary of last n episodes for trend awareness."""
        if not self.episode_log:
            return ""
        recent = self.episode_log[-n:]
        rewards = [e["total_reward"] for e in recent]
        trend = "IMPROVING" if len(rewards) >= 2 and rewards[-1] > rewards[0] \
                else "DEGRADING" if len(rewards) >= 2 and rewards[-1] < rewards[0] \
                else "STABLE"
        avg_r = np.mean(rewards)
        lines = [
            f"[Episodic Memory - Recent {len(recent)} episodes]",
            f"  Performance trend: {trend}",
            f"  Avg total reward:  {avg_r:.2f}",
        ]
        return "\n".join(lines)

    def get_context_string(self) -> str:
        """Full episodic context string for SLM prompt."""
        parts = []
        hotspots = self.get_hotspot_summary()
        perf = self.get_recent_performance()
        if hotspots:
            parts.append(hotspots)
        if perf:
            parts.append(perf)
        return "\n".join(parts)

    def _save(self):
        """Persist episodic memory to disk."""
        if not self.save_path:
            return
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "episode_count": self.episode_count,
            "hotspots": {
                tl_id: {
                    "trigger_count": r.trigger_count,
                    "total_episodes_seen": r.total_episodes_seen,
                    "avg_queue": r.avg_queue,
                    "avg_wait": r.avg_wait,
                    "last_episode": r.last_episode,
                }
                for tl_id, r in self.hotspots.items()
            },
            "episode_log": self.episode_log[-50:],  # save last 50 only
        }
        with open(self.save_path, "w") as f:
            json.dump(data, f, indent=2)

    def _load(self):
        """Load episodic memory from disk."""
        try:
            with open(self.save_path) as f:
                data = json.load(f)
            self.episode_count = data.get("episode_count", 0)
            self.episode_log = data.get("episode_log", [])
            for tl_id, hdata in data.get("hotspots", {}).items():
                if tl_id in self.hotspots:
                    r = self.hotspots[tl_id]
                    r.trigger_count = hdata.get("trigger_count", 0)
                    r.total_episodes_seen = hdata.get("total_episodes_seen", 0)
                    r.avg_queue = hdata.get("avg_queue", 0.0)
                    r.avg_wait = hdata.get("avg_wait", 0.0)
                    r.last_episode = hdata.get("last_episode", -1)
            print(f"[EpisodicMemory] Loaded memory from {self.save_path} "
                  f"({self.episode_count} episodes)")
        except Exception as e:
            print(f"[EpisodicMemory] Could not load memory: {e}. Starting fresh.")


# ─────────────────────────────────────────────────────────────────────────────
# Unified Memory Module — combines both layers
# ─────────────────────────────────────────────────────────────────────────────

class MemoryModule:
    """
    Unified interface combining WorkingMemory and EpisodicMemory.
    This is what the main training loop and CP4 will interact with.

    Usage pattern:
        memory = MemoryModule(tl_ids=env.tl_ids)

        # At each step:
        memory.update(info, rewards, urgencies)
        context = memory.get_slm_context()    # → fed to SLMReasoner

        # At episode end:
        memory.end_episode(episode_id, total_rewards)
    """

    def __init__(
        self,
        tl_ids: List[str],
        working_window: int = 10,
        memory_save_path: Optional[str] = "results/memory/episodic_memory.json",
    ):
        self.tl_ids = tl_ids
        self.working = WorkingMemory(tl_ids, window=working_window)
        self.episodic = EpisodicMemory(tl_ids, save_path=memory_save_path)

        # Accumulators for end-of-episode summary
        self._ep_rewards: Dict[str, float] = {tl: 0.0 for tl in tl_ids}
        self._ep_waits: Dict[str, List[float]] = {tl: [] for tl in tl_ids}
        self._ep_queues: Dict[str, List[float]] = {tl: [] for tl in tl_ids}
        self._ep_high_urgency: Dict[str, int] = {tl: 0 for tl in tl_ids}

        print(f"[MemoryModule] Initialized for {len(tl_ids)} intersections.")
        if self.episodic.episode_count > 0:
            print(f"[MemoryModule] Resuming from episode {self.episodic.episode_count}")

    def update(
        self,
        info: dict,
        rewards: Dict[str, float],
        urgencies: Dict[str, str],
    ):
        """
        Call this every step with CP1's info dict, CP1's rewards, and CP2's urgencies.
        """
        # Update working memory
        self.working.update(info, rewards, urgencies)

        # Accumulate episode stats
        for tl_id in self.tl_ids:
            self._ep_rewards[tl_id] += rewards.get(tl_id, 0.0)
            tl_data = info.get("intersections", {}).get(tl_id, {})
            lanes = tl_data.get("lanes", [])
            if lanes:
                self._ep_waits[tl_id].append(
                    max(l.get("wait", 0) for l in lanes)
                )
                self._ep_queues[tl_id].append(
                    max(l.get("queue", 0) for l in lanes)
                )
            if urgencies.get(tl_id) == "HIGH":
                self._ep_high_urgency[tl_id] += 1

    def get_slm_context(self, max_chars: int = 600) -> str:
        """
        Returns a combined memory context string for the SLM prompt.
        Kept under max_chars to avoid bloating the prompt.
        """
        parts = []
        working_ctx = self.working.get_context_string()
        episodic_ctx = self.episodic.get_context_string()

        if working_ctx:
            parts.append(working_ctx)
        if episodic_ctx:
            parts.append(episodic_ctx)

        full = "\n".join(parts)
        # Truncate if too long (protect SLM context window)
        if len(full) > max_chars:
            full = full[:max_chars] + "\n  ...(truncated)"
        return full

    def end_episode(self, episode_id: int, total_rewards: Optional[Dict[str, float]] = None):
        """
        Call this at the end of each episode to update episodic memory
        and reset working memory for the next episode.
        """
        rewards = total_rewards or self._ep_rewards

        avg_wait = {
            tl: float(np.mean(v)) if v else 0.0
            for tl, v in self._ep_waits.items()
        }
        avg_queue = {
            tl: float(np.mean(v)) if v else 0.0
            for tl, v in self._ep_queues.items()
        }

        self.episodic.record_episode(
            episode_id=episode_id,
            total_rewards=rewards,
            avg_wait=avg_wait,
            avg_queue=avg_queue,
            high_urgency_counts=dict(self._ep_high_urgency),
            episode_length=len(next(iter(self._ep_waits.values()), [])),
        )

        # Print episode summary
        total_r = sum(rewards.values())
        worst_tl = max(avg_wait, key=avg_wait.get) if avg_wait else "?"
        print(
            f"[MemoryModule] Episode {episode_id} done | "
            f"total_reward={total_r:.1f} | "
            f"worst_wait={avg_wait.get(worst_tl, 0):.1f}s @ {worst_tl}"
        )

        # Reset for next episode
        self.working.reset()
        self._ep_rewards = {tl: 0.0 for tl in self.tl_ids}
        self._ep_waits = {tl: [] for tl in self.tl_ids}
        self._ep_queues = {tl: [] for tl in self.tl_ids}
        self._ep_high_urgency = {tl: 0 for tl in self.tl_ids}

    def save(self):
        """Force-save episodic memory to disk."""
        self.episodic._save()
        print(f"[MemoryModule] Saved episodic memory.")


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("CP3 Smoke Test — Memory Module")
    print("=" * 60)

    TL_IDS = ["n_0_0", "n_0_1", "n_1_0", "n_1_1"]
    memory = MemoryModule(tl_ids=TL_IDS, memory_save_path=None)  # No disk save for test

    # Simulate 2 episodes with 15 steps each
    for episode in range(1, 3):
        print(f"\n--- Episode {episode} ---")
        for step in range(15):
            # Simulate worsening congestion at n_0_0
            mock_info = {
                "sim_time_s": step * 5,
                "step": step,
                "intersections": {
                    "n_0_0": {
                        "phase": 0,
                        "lanes": [{"lane_id": "l1", "queue": 5 + step * 0.5,
                                   "wait": 20 + step * 3.0, "occupancy": 40.0,
                                   "time_since_green": step * 2.0}]
                    },
                    "n_0_1": {
                        "phase": 2,
                        "lanes": [{"lane_id": "l2", "queue": 1.0,
                                   "wait": 5.0, "occupancy": 10.0,
                                   "time_since_green": 2.0}]
                    },
                    "n_1_0": {
                        "phase": 0,
                        "lanes": [{"lane_id": "l3", "queue": 3.0,
                                   "wait": 15.0, "occupancy": 25.0,
                                   "time_since_green": 5.0}]
                    },
                    "n_1_1": {
                        "phase": 2,
                        "lanes": [{"lane_id": "l4", "queue": 8 + step * 0.3,
                                   "wait": 55 + step * 2.0, "occupancy": 70.0,
                                   "time_since_green": 30.0}]
                    },
                }
            }
            mock_rewards  = {"n_0_0": -5.0, "n_0_1": -1.0, "n_1_0": -2.0, "n_1_1": -6.0}
            mock_urgencies = {
                "n_0_0": "HIGH" if step > 5 else "MEDIUM",
                "n_0_1": "LOW",
                "n_1_0": "LOW",
                "n_1_1": "HIGH" if step > 3 else "MEDIUM",
            }
            memory.update(mock_info, mock_rewards, mock_urgencies)

        # Print working memory context mid-episode style
        print("\n[Working memory context at end of episode]:")
        print(memory.working.get_context_string())

        print(f"\n[Trend for n_0_0]: {memory.working.get_trend('n_0_0')}")
        print(f"[Trend for n_0_1]: {memory.working.get_trend('n_0_1')}")

        memory.end_episode(episode_id=episode)

    # Print full SLM context after 2 episodes
    print("\n" + "=" * 50)
    print("[Full SLM context after 2 episodes]:")
    print(memory.get_slm_context())

    # Verify episodic memory captured hotspots
    hotspot_n00 = memory.episodic.hotspots["n_0_0"]
    assert hotspot_n00.trigger_count > 0, "n_0_0 should be a hotspot!"
    print(f"\n✅ n_0_0 hotspot correctly recorded: "
          f"{hotspot_n00.trigger_count} HIGH triggers")

    print("\n" + "=" * 60)
    print("✅ CP3 PASSED — Memory Module working correctly.")
    print("Next: CP4 — MA2C + SLM Action Fusion Layer.")
    print("=" * 60)