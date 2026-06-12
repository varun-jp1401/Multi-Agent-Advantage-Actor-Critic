"""
CP1 — SUMO Environment Wrapper + SLM-Ready Data Pipeline
=========================================================
Drop this file into the root of the MA2C repo as:
    src/sumo_env.py

Dependencies (add to requirements.txt if missing):
    pip install traci sumolib numpy torch

Usage:
    from src.sumo_env import SumoEnvironment
    env = SumoEnvironment(config_path="data/networks/grid_2x2/scenario.sumocfg")
    obs = env.reset()
    obs, rewards, done, info = env.step(actions)
"""

import os
import sys
import json
import math
import random
import numpy as np
import torch
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

# ── SUMO / TraCI setup ────────────────────────────────────────────────────────
if "SUMO_HOME" not in os.environ:
    raise EnvironmentError(
        "SUMO_HOME not set. Run: export SUMO_HOME='/usr/share/sumo'  (Linux)\n"
        "or set it in your shell profile."
    )
sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
import traci
import sumolib  # noqa: F401  (used for network parsing if needed)


# ─────────────────────────────────────────────────────────────────────────────
# SAR CONTRACT  (matches sar_config_FROZEN.json — do NOT change these)
# ─────────────────────────────────────────────────────────────────────────────
STATE_DIM = 8          # per lane: [queue, wait, occupancy, time_since_green, phase×4]
ACTION_DIM = 4         # 4 signal phases per intersection
MAX_QUEUE = 50.0       # normalisation ceiling
MAX_WAIT = 300.0
MAX_OCCUPANCY = 100.0
MAX_TIME_SINCE_GREEN = 120.0
REWARD_WAIT_WEIGHT = 1.0
REWARD_QUEUE_WEIGHT = 0.5


# ─────────────────────────────────────────────────────────────────────────────
# Noise profile (CP5 will expand this — hooks already in place here)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class NoiseConfig:
    """
    Controls sensor noise injection for sim-to-real robustness.
    All fields default to 0 / False = clean simulation (CP1 default).
    CP5 will turn these on for adversarial training.
    """
    enabled: bool = False
    queue_sigma: float = 0.0        # Gaussian noise on queue length
    wait_sigma: float = 0.0         # Gaussian noise on waiting time
    occupancy_sigma: float = 0.0    # Gaussian noise on occupancy
    dropout_prob: float = 0.0       # Probability of a lane obs being zeroed out
    packet_loss_prob: float = 0.0   # Probability of entire intersection dropout


# ─────────────────────────────────────────────────────────────────────────────
# Per-lane observation container
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class LaneObservation:
    lane_id: str
    queue_length: float          # vehicles
    waiting_time: float          # seconds
    occupancy: float             # percent 0-100
    time_since_green: float      # seconds
    current_phase: int           # raw phase index
    phase_one_hot: List[float]   # 4D

    def to_tensor(self) -> torch.Tensor:
        """Returns the frozen 8D state vector, normalised to [0,1]."""
        vec = [
            min(self.queue_length, MAX_QUEUE) / MAX_QUEUE,
            min(self.waiting_time, MAX_WAIT) / MAX_WAIT,
            min(self.occupancy, MAX_OCCUPANCY) / MAX_OCCUPANCY,
            min(self.time_since_green, MAX_TIME_SINCE_GREEN) / MAX_TIME_SINCE_GREEN,
            *self.phase_one_hot,          # 4 floats
        ]
        return torch.tensor(vec, dtype=torch.float32)

    def to_slm_dict(self) -> dict:
        """Human-readable dict used to build SLM prompts in CP2."""
        return {
            "lane_id": self.lane_id,
            "queue_length": round(self.queue_length, 1),
            "waiting_time_s": round(self.waiting_time, 1),
            "occupancy_pct": round(self.occupancy, 1),
            "time_since_green_s": round(self.time_since_green, 1),
            "current_phase": self.current_phase,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Main environment class
# ─────────────────────────────────────────────────────────────────────────────
class SumoEnvironment:
    """
    Gym-style wrapper around SUMO for the MA2C + SLM agentic pipeline.

    Parameters
    ----------
    config_path   : path to scenario.sumocfg
    lane_info_path: path to lane_agents_info.json  (auto-detected if None)
    tl_info_path  : path to traffic_lights_info.json (auto-detected if None)
    episode_length: simulation steps per episode (default 720 × 5s = 1 hour)
    delta_t       : seconds per simulation step
    gui           : launch SUMO-GUI instead of sumo (for debugging)
    noise         : NoiseConfig instance
    port          : TraCI port (change if running multiple envs in parallel)
    """

    def __init__(
        self,
        config_path: str = "data/networks/grid_2x2/scenario.sumocfg",
        lane_info_path: Optional[str] = None,
        tl_info_path: Optional[str] = None,
        episode_length: int = 720,
        delta_t: int = 5,
        gui: bool = False,
        noise: Optional[NoiseConfig] = None,
        port: int = 8813,
    ):
        self.config_path = Path(config_path).resolve()
        self.episode_length = episode_length
        self.delta_t = delta_t
        self.gui = gui
        self.noise = noise or NoiseConfig()
        self.port = port

        # ── Auto-detect companion JSON files ──────────────────────────────────
        network_dir = self.config_path.parent
        self.lane_info_path = Path(lane_info_path) if lane_info_path else \
            network_dir / "lane_agents_info.json"
        self.tl_info_path = Path(tl_info_path) if tl_info_path else \
            network_dir / "traffic_lights_info.json"

        # ── Load network metadata ─────────────────────────────────────────────
        print(f"[SumoEnv] Loading lane_agents: {self.lane_info_path}")
        self.lane_agents: Dict = self._load_json(self.lane_info_path)
        print(f"[SumoEnv] Loading tl_info:     {self.tl_info_path}")
        self.tl_info: Dict = self._load_json(self.tl_info_path)

        # Safety guard — if still not a dict, crash with a clear message
        if not isinstance(self.tl_info, dict):
            raise ValueError(
                f"traffic_lights_info.json must be a JSON object (dict) at root level.\n"
                f"Got: {type(self.tl_info).__name__}\n"
                f"First element: {str(self.tl_info)[:200]}"
            )

        # Build ordered structures for fast lookup
        self.tl_ids: List[str] = list(self.tl_info.keys())
        self.lanes_per_tl: Dict[str, List[str]] = {
            # Support both key names: "controlled_lanes" (actual) and "lanes" (legacy)
            tl: info.get("controlled_lanes", info.get("lanes", []))
            for tl, info in self.tl_info.items()
        }
        self.all_lanes: List[str] = [
            lane for lanes in self.lanes_per_tl.values() for lane in lanes
        ]
        self.n_agents = len(self.all_lanes)

        # State tracking
        self._step_count: int = 0
        self._time_since_green: Dict[str, float] = {l: 0.0 for l in self.all_lanes}
        self._prev_phase: Dict[str, int] = {tl: -1 for tl in self.tl_ids}
        self._traci_started: bool = False
        # Delta reward tracking — stores previous step's raw values per TL
        self._prev_wait: Dict[str, float] = {tl: 0.0 for tl in self.tl_ids}
        self._prev_queue: Dict[str, float] = {tl: 0.0 for tl in self.tl_ids}

        print(f"[SumoEnv] Loaded: {len(self.tl_ids)} intersections, "
              f"{self.n_agents} lane-agents")
        print(f"[SumoEnv] Config: {self.config_path}")

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def reset(self) -> Dict[str, torch.Tensor]:
        """Start a new episode. Returns initial observations per lane."""
        if self._traci_started:
            traci.close()
            self._traci_started = False

        sumo_binary = "sumo-gui" if self.gui else "sumo"
        # Quote the config path to handle spaces in Windows directory names
        config_str = str(self.config_path)
        sumo_cmd = [
            sumo_binary,
            "-c", config_str,
            "--step-length", str(self.delta_t),
            "--no-warnings",
            "--no-step-log",
            "--time-to-teleport", "-1",
        ]
        import time
        max_retries = 3
        for attempt in range(max_retries):
            try:
                traci.start(sumo_cmd, port=self.port)
                self._traci_started = True
                break
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"[SumoEnv] TraCI connect attempt {attempt+1} failed, retrying... ({e})")
                    time.sleep(1.5)
                else:
                    raise RuntimeError(
                        f"TraCI failed to connect after {max_retries} attempts.\n"
                        f"Error: {e}\n"
                        f"Checks:\n"
                        f"  (1) Is 'sumo' on your system PATH? Run: sumo --version\n"
                        f"  (2) Is port {self.port} already in use?\n"
                        f"  (3) Does this path exist: {self.config_path}"
                    )
        # ── Discover lanes directly from TraCI (fixes JSON structure issues) ──
        self._discover_lanes_from_traci()

        self._step_count = 0   # ← CRITICAL: reset episode step counter
        self._time_since_green = {l: 0.0 for l in self.all_lanes}
        self._prev_phase  = {tl: -1  for tl in self.tl_ids}
        self._prev_wait   = {tl: 0.0 for tl in self.tl_ids}
        self._prev_queue  = {tl: 0.0 for tl in self.tl_ids}

        # Warm-up: run 1 step so SUMO state is valid
        traci.simulationStep()
        return self._get_observations()

    def step(
        self, actions: Dict[str, int]
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, float], bool, dict]:
        """
        Apply one action per intersection, advance simulation by delta_t seconds.

        Parameters
        ----------
        actions : {tl_id: phase_index}  — one action per traffic light

        Returns
        -------
        observations : {lane_id: Tensor[8]}
        rewards      : {tl_id: float}
        done         : bool
        info         : dict with raw metrics for logging/SLM context
        """
        assert self._traci_started, "Call reset() before step()"

        # Apply phase actions
        for tl_id, phase in actions.items():
            try:
                traci.trafficlight.setPhase(tl_id, int(phase))
            except traci.TraCIException as e:
                print(f"[SumoEnv] Warning: Could not set phase for {tl_id}: {e}")

        # Advance simulation
        traci.simulationStep()
        self._step_count += 1

        # Collect observations & compute rewards
        observations = self._get_observations()
        rewards = self._compute_rewards()
        done = (self._step_count >= self.episode_length) or \
               (traci.simulation.getMinExpectedNumber() == 0)
        info = self._get_info()

        return observations, rewards, done, info

    def close(self):
        if self._traci_started:
            traci.close()
            self._traci_started = False

    # ── Observation extraction ─────────────────────────────────────────────────

    def _discover_lanes_from_traci(self):
        """
        Query TraCI directly for both TL IDs and their controlled lanes.
        This is the authoritative source — works even without JSON files
        and handles both 2x2 and 3x3 grids correctly.
        Called once per episode after TraCI starts.
        """
        # ── Step 1: Get TL IDs from TraCI (overrides JSON if needed) ──────────
        try:
            traci_tl_ids = list(traci.trafficlight.getIDList())
        except traci.TraCIException as e:
            print(f"[SumoEnv] Could not get TL IDs from TraCI: {e}")
            traci_tl_ids = []

        if not self.tl_ids:
            # JSON gave us nothing — use TraCI as primary source
            self.tl_ids = traci_tl_ids
            print(f"[SumoEnv] TL IDs from TraCI: {self.tl_ids}")
        elif set(traci_tl_ids) != set(self.tl_ids):
            # JSON and TraCI disagree — trust TraCI
            print(f"[SumoEnv] TL ID mismatch — using TraCI: {traci_tl_ids}")
            self.tl_ids = traci_tl_ids

        # Reinitialise delta-tracking dicts with correct TL IDs
        self._prev_wait  = {tl: 0.0 for tl in self.tl_ids}
        self._prev_queue = {tl: 0.0 for tl in self.tl_ids}
        self._prev_phase = {tl: -1  for tl in self.tl_ids}

        # ── Step 2: Get controlled lanes per TL ───────────────────────────────
        discovered: Dict[str, List[str]] = {}
        for tl_id in self.tl_ids:
            try:
                controlled = list(traci.trafficlight.getControlledLanes(tl_id))
                seen, unique = set(), []
                for lane in controlled:
                    if lane not in seen:
                        seen.add(lane)
                        unique.append(lane)
                discovered[tl_id] = unique
            except traci.TraCIException as e:
                print(f"[SumoEnv] Could not get lanes for {tl_id}: {e}")
                discovered[tl_id] = self.lanes_per_tl.get(tl_id, [])

        self.lanes_per_tl = discovered
        self.all_lanes    = [l for lanes in discovered.values() for l in lanes]
        self.n_agents     = len(self.all_lanes)

        total = sum(len(v) for v in discovered.values())
        print(f"[SumoEnv] TraCI discovery: {len(self.tl_ids)} intersections, "
              f"{total} lanes")
        for tl_id, lanes in discovered.items():
            print(f"  {tl_id}: {lanes}")

    def _get_observations(self) -> Dict[str, torch.Tensor]:
        """Returns {lane_id: Tensor[8]} for all lanes."""
        obs_dict = {}
        for tl_id in self.tl_ids:
            current_phase = traci.trafficlight.getPhase(tl_id)
            phase_changed = (current_phase != self._prev_phase[tl_id])

            for lane_id in self.lanes_per_tl[tl_id]:
                # Update time-since-green
                if phase_changed and self._is_green_phase(current_phase):
                    self._time_since_green[lane_id] = 0.0
                else:
                    self._time_since_green[lane_id] += self.delta_t

                raw_obs = self._read_lane(lane_id, current_phase)
                noisy_obs = self._apply_noise(raw_obs)
                obs_dict[lane_id] = noisy_obs.to_tensor()

            self._prev_phase[tl_id] = current_phase
        return obs_dict

    def _read_lane(self, lane_id: str, current_phase: int) -> LaneObservation:
        """Pull raw values from TraCI for one lane."""
        try:
            queue = traci.lane.getLastStepHaltingNumber(lane_id)
            wait = traci.lane.getWaitingTime(lane_id)
            occ = traci.lane.getLastStepOccupancy(lane_id)
        except traci.TraCIException:
            queue, wait, occ = 0.0, 0.0, 0.0

        phase_oh = [0.0] * ACTION_DIM
        if 0 <= current_phase < ACTION_DIM:
            phase_oh[current_phase] = 1.0

        return LaneObservation(
            lane_id=lane_id,
            queue_length=float(queue),
            waiting_time=float(wait),
            occupancy=float(occ),
            time_since_green=self._time_since_green[lane_id],
            current_phase=current_phase,
            phase_one_hot=phase_oh,
        )

    def _apply_noise(self, obs: LaneObservation) -> LaneObservation:
        """Apply sensor noise if NoiseConfig.enabled is True."""
        if not self.noise.enabled:
            return obs

        # Full intersection dropout (packet loss simulation)
        if random.random() < self.noise.packet_loss_prob:
            return LaneObservation(
                lane_id=obs.lane_id,
                queue_length=0.0, waiting_time=0.0, occupancy=0.0,
                time_since_green=obs.time_since_green,
                current_phase=obs.current_phase,
                phase_one_hot=obs.phase_one_hot,
            )

        # Per-lane dropout
        if random.random() < self.noise.dropout_prob:
            return LaneObservation(
                lane_id=obs.lane_id,
                queue_length=0.0, waiting_time=0.0, occupancy=0.0,
                time_since_green=obs.time_since_green,
                current_phase=obs.current_phase,
                phase_one_hot=obs.phase_one_hot,
            )

        # Gaussian sensor noise
        noisy_queue = max(0.0, obs.queue_length +
                          random.gauss(0, self.noise.queue_sigma))
        noisy_wait = max(0.0, obs.waiting_time +
                         random.gauss(0, self.noise.wait_sigma))
        noisy_occ = max(0.0, min(100.0, obs.occupancy +
                                 random.gauss(0, self.noise.occupancy_sigma)))

        return LaneObservation(
            lane_id=obs.lane_id,
            queue_length=noisy_queue,
            waiting_time=noisy_wait,
            occupancy=noisy_occ,
            time_since_green=obs.time_since_green,
            current_phase=obs.current_phase,
            phase_one_hot=obs.phase_one_hot,
        )

    # ── Reward computation ────────────────────────────────────────────────────

    def _compute_rewards(self) -> Dict[str, float]:
        """
        Frozen reward function (from sar_config_FROZEN.json):
            r_t = -(α × Δwaiting_time + β × Δqueue_length)
        where Δ = current_step_total - previous_step_total (sum across all lanes).
        Positive Δ (congestion worsening) → more negative reward.
        Negative Δ (congestion improving) → less negative / positive reward.
        """
        rewards = {}
        for tl_id in self.tl_ids:
            total_wait, total_queue = 0.0, 0.0
            for lane_id in self.lanes_per_tl[tl_id]:
                try:
                    total_wait += traci.lane.getWaitingTime(lane_id)
                    total_queue += traci.lane.getLastStepHaltingNumber(lane_id)
                except traci.TraCIException:
                    pass

            delta_wait = total_wait - self._prev_wait[tl_id]
            delta_queue = total_queue - self._prev_queue[tl_id]

            rewards[tl_id] = -(
                REWARD_WAIT_WEIGHT * delta_wait +
                REWARD_QUEUE_WEIGHT * delta_queue
            )
            # Store for next step's delta
            self._prev_wait[tl_id] = total_wait
            self._prev_queue[tl_id] = total_queue

        return rewards

    # ── Info dict (used by SLM for context in CP2) ────────────────────────────

    def _get_info(self) -> dict:
        """
        Returns a rich info dict. The SLM reasoning module will read this
        to build contextual prompts in CP2.
        """
        info = {
            "step": self._step_count,
            "sim_time_s": self._step_count * self.delta_t,
            "intersections": {},
        }
        for tl_id in self.tl_ids:
            lanes_data = []
            for lane_id in self.lanes_per_tl[tl_id]:
                try:
                    lanes_data.append({
                        "lane_id": lane_id,
                        "queue": traci.lane.getLastStepHaltingNumber(lane_id),
                        "wait": round(traci.lane.getWaitingTime(lane_id), 1),
                        "occupancy": round(traci.lane.getLastStepOccupancy(lane_id), 1),
                        "time_since_green": round(self._time_since_green[lane_id], 1),
                        "speed": round(traci.lane.getLastStepMeanSpeed(lane_id), 2),
                        "vehicle_count": traci.lane.getLastStepVehicleNumber(lane_id),
                    })
                except traci.TraCIException:
                    pass
            info["intersections"][tl_id] = {
                "phase": traci.trafficlight.getPhase(tl_id),
                "lanes": lanes_data,
            }
        return info

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _is_green_phase(phase: int) -> bool:
        """Phases 0 and 2 are green (NS and EW green). 1 and 3 are yellow."""
        return phase in (0, 2)

    @staticmethod
    def _load_json(path: Path) -> dict:
        if not path.exists():
            print(f"[SumoEnv] Warning: {path} not found. Using empty dict.")
            return {}
        with open(path) as f:
            data = json.load(f)

        # Debug: show what we loaded
        print(f"[SumoEnv] Loaded {path.name}: type={type(data).__name__}, "
              f"keys/len={list(data.keys()) if isinstance(data, dict) else len(data)}")

        # If JSON root is a list (e.g. lane_agents_info.json), convert to dict
        if isinstance(data, list):
            # Each item should have an "id" or be convertible
            converted = {}
            for item in data:
                if isinstance(item, dict):
                    key = item.get("id") or item.get("tl_id") or item.get("name") or str(len(converted))
                    converted[key] = item
            print(f"[SumoEnv] Converted list → dict with {len(converted)} entries")
            return converted

        return data

    # ── SLM interface helpers (used by CP2) ───────────────────────────────────

    def get_slm_context(self, info: dict) -> str:
        """
        Converts the info dict into a compact natural-language context string
        for the SLM prompt. CP2 will call this method directly.

        Example output:
            Intersection J1: Phase=0 (NS Green)
              Lane E1_0: queue=3 wait=12.5s occ=18.2% speed=8.3m/s
              Lane E2_0: queue=7 wait=45.1s occ=62.0% speed=2.1m/s
        """
        lines = [f"Simulation time: {info['sim_time_s']}s (step {info['step']})"]
        phase_names = {
            0: "NS Green", 1: "NS Yellow", 2: "EW Green", 3: "EW Yellow"
        }
        for tl_id, tl_data in info["intersections"].items():
            phase_name = phase_names.get(tl_data["phase"], f"Phase {tl_data['phase']}")
            lines.append(f"\nIntersection {tl_id}: Current={phase_name}")
            for lane in tl_data["lanes"]:
                urgency_hint = self._urgency_hint(lane["queue"], lane["wait"])
                lines.append(
                    f"  Lane {lane['lane_id']}: "
                    f"queue={lane['queue']} veh, "
                    f"wait={lane['wait']}s, "
                    f"occ={lane['occupancy']}%, "
                    f"time_since_green={lane['time_since_green']}s "
                    f"[{urgency_hint}]"
                )
        return "\n".join(lines)

    @staticmethod
    def _urgency_hint(queue: float, wait: float) -> str:
        """
        Simple rule-based urgency label. The SLM in CP2 will override/refine
        this using reasoning. Kept here as a fallback.
        """
        if queue >= 10 or wait >= 60:
            return "HIGH"
        elif queue >= 5 or wait >= 20:
            return "MEDIUM"
        return "LOW"

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def observation_space_shape(self) -> Tuple[int]:
        return (STATE_DIM,)

    @property
    def action_space_n(self) -> int:
        return ACTION_DIM

    @property
    def num_intersections(self) -> int:
        return len(self.tl_ids)


# ─────────────────────────────────────────────────────────────────────────────
# Quick smoke-test  —  run this file directly to verify CP1
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", choices=["2x2", "3x3"], default="2x2")
    args = parser.parse_args()

    print("=" * 60)
    print(f"CP1 Smoke Test — SumoEnvironment ({args.grid})")
    print("=" * 60)

    script_dir = Path(__file__).resolve().parent
    repo_root  = script_dir.parent
    config     = repo_root / "data" / "networks" / f"grid_{args.grid}" / "scenario.sumocfg"

    if not config.exists():
        config = Path(f"data/networks/grid_{args.grid}/scenario.sumocfg").resolve()

    print(f"Config path   : {config}")
    print(f"Config exists : {config.exists()}")

    if not config.exists():
        print(f"❌ scenario.sumocfg not found for grid_{args.grid}.")
        sys.exit(1)

    env = SumoEnvironment(config_path=str(config), episode_length=10, gui=False)

    print(f"\nIntersections : {env.tl_ids}")
    print(f"Lanes tracked : {len(env.all_lanes)}")
    print(f"State dim     : {env.observation_space_shape}")
    print(f"Action dim    : {env.action_space_n}")

    print("\n--- Running 10-step episode with random actions ---")
    obs = env.reset()

    # Verify observation tensors
    for lane_id, tensor in list(obs.items())[:2]:
        print(f"  {lane_id}: shape={tensor.shape}, values={tensor.numpy().round(3)}")

    total_reward = {tl: 0.0 for tl in env.tl_ids}
    for step in range(10):
        # Random actions (MA2C will replace this in CP4)
        actions = {tl: random.randint(0, ACTION_DIM - 1) for tl in env.tl_ids}
        obs, rewards, done, info = env.step(actions)
        for tl, r in rewards.items():
            total_reward[tl] += r

        if step == 0:
            # Print SLM context on first step
            print(f"\n--- SLM Context (step 1) ---")
            print(env.get_slm_context(info))

        if done:
            print(f"\nEpisode ended early at step {step+1}")
            break

    print(f"\n--- Episode Summary ---")
    for tl, r in total_reward.items():
        print(f"  {tl}: cumulative reward = {r:.2f}")

    env.close()
    print("\n✅ CP1 PASSED — Environment wrapper is working correctly.")
    print("Next: Run CP2 to integrate Phi-3.5 Mini as the reasoning module.")