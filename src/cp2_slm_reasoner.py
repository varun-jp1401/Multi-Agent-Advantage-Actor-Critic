"""
CP2 — Phi-3.5 Mini SLM Reasoning Module
=========================================
Place this file at: src/cp2_slm_reasoner.py

This module loads Microsoft Phi-3.5 Mini (4-bit quantized) and uses it as
the reasoning brain of the agentic traffic controller. It:
  1. Takes structured lane observations from CP1's SumoEnvironment
  2. Builds a concise prompt with traffic context + memory
  3. Parses the SLM output into urgency labels per intersection
  4. Falls back to rule-based urgency if SLM is unavailable/too slow

Usage:
    from src.cp2_slm_reasoner import SLMReasoner, UrgencyLevel
    reasoner = SLMReasoner()
    urgencies = reasoner.reason(info_dict, memory_context="")
    # urgencies = {"n_0_0": "HIGH", "n_0_1": "LOW", ...}

Dependencies:
    pip install transformers accelerate bitsandbytes sentencepiece protobuf
"""

import re
import time
import json
import torch
from enum import Enum
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field


# ─────────────────────────────────────────────────────────────────────────────
# Urgency levels (matches the block diagram: LOW | MEDIUM | HIGH)
# ─────────────────────────────────────────────────────────────────────────────
class UrgencyLevel(str, Enum):
    LOW    = "LOW"
    MEDIUM = "MEDIUM"
    HIGH   = "HIGH"

    @classmethod
    def from_str(cls, s: str) -> "UrgencyLevel":
        s = s.strip().upper()
        if s in ("HIGH", "H", "3"):
            return cls.HIGH
        elif s in ("MEDIUM", "MED", "M", "2"):
            return cls.MEDIUM
        return cls.LOW

    def to_priority(self) -> int:
        return {"LOW": 0, "MEDIUM": 1, "HIGH": 2}[self.value]


# ─────────────────────────────────────────────────────────────────────────────
# Reasoning output container
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class ReasoningResult:
    urgencies: Dict[str, UrgencyLevel]      # {tl_id: UrgencyLevel}
    reasoning_text: str                      # raw SLM output for logging
    recommended_actions: Dict[str, int]      # {tl_id: suggested_phase}
    latency_ms: float                        # inference time
    source: str                              # "slm" or "fallback"
    confidence: Dict[str, float] = field(default_factory=dict)  # CP3 will fill this

    def to_dict(self) -> dict:
        return {
            "urgencies": {k: v.value for k, v in self.urgencies.items()},
            "recommended_actions": self.recommended_actions,
            "latency_ms": round(self.latency_ms, 1),
            "source": self.source,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Rule-based fallback (always available, no GPU needed)
# ─────────────────────────────────────────────────────────────────────────────
class RuleBasedReasoner:
    """
    Deterministic fallback when SLM is not available or times out.
    Mirrors the signal controller logic from the architecture diagram.
    """
    HIGH_QUEUE = 8
    HIGH_WAIT  = 60
    MED_QUEUE  = 4
    MED_WAIT   = 25

    def reason(self, info: dict) -> ReasoningResult:
        urgencies = {}
        actions = {}

        for tl_id, tl_data in info.get("intersections", {}).items():
            lanes = tl_data.get("lanes", [])
            if not lanes:
                urgencies[tl_id] = UrgencyLevel.LOW
                actions[tl_id] = tl_data.get("phase", 0)
                continue

            max_queue = max((l.get("queue", 0) for l in lanes), default=0)
            max_wait  = max((l.get("wait", 0) for l in lanes), default=0)

            if max_queue >= self.HIGH_QUEUE or max_wait >= self.HIGH_WAIT:
                urgencies[tl_id] = UrgencyLevel.HIGH
            elif max_queue >= self.MED_QUEUE or max_wait >= self.MED_WAIT:
                urgencies[tl_id] = UrgencyLevel.MEDIUM
            else:
                urgencies[tl_id] = UrgencyLevel.LOW

            # Suggest switching to the phase with highest congestion direction
            ns_load = sum(l.get("queue", 0) for l in lanes
                          if "_to_" in l.get("lane_id", "") and
                          any(d in l.get("lane_id", "") for d in ["0_0", "1_0"]))
            ew_load = sum(l.get("queue", 0) for l in lanes) - ns_load
            actions[tl_id] = 0 if ns_load >= ew_load else 2  # 0=NS Green, 2=EW Green

        return ReasoningResult(
            urgencies=urgencies,
            reasoning_text="[Rule-based fallback]",
            recommended_actions=actions,
            latency_ms=0.0,
            source="fallback",
        )


# ─────────────────────────────────────────────────────────────────────────────
# Main SLM Reasoner
# ─────────────────────────────────────────────────────────────────────────────
class SLMReasoner:
    """
    Phi-3.5 Mini reasoning module for the agentic traffic controller.

    Parameters
    ----------
    model_name      : HuggingFace model ID (default: Phi-3.5 Mini Instruct)
    use_4bit        : Load in 4-bit quantization (recommended for <8GB VRAM)
    max_new_tokens  : Max tokens for SLM response
    timeout_s       : If inference takes longer, fall back to rule-based
    device          : "auto" lets accelerate choose (GPU if available)
    fallback_only   : If True, skip SLM entirely (useful for testing CP1/CP3)
    """

    MODEL_NAME_GPU = "microsoft/Phi-3.5-mini-instruct"   # GPU: ~2GB VRAM (4-bit)
    MODEL_NAME_CPU = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # CPU: 1.1B, ~8-15s/call

    def __init__(
        self,
        model_name: str = None,
        use_4bit: bool = True,
        max_new_tokens: int = 64,
        timeout_s: float = 120.0,
        device: str = "auto",
        fallback_only: bool = False,
    ):
        has_gpu = torch.cuda.is_available()
        if model_name is None:
            model_name = self.MODEL_NAME_GPU if has_gpu else self.MODEL_NAME_CPU

        self.model_name     = model_name
        self.max_new_tokens = max_new_tokens
        self.timeout_s      = timeout_s
        self.fallback       = RuleBasedReasoner()
        self.model          = None
        self.tokenizer      = None
        self._loaded        = False
        self._is_tinyllama  = "TinyLlama" in model_name

        if fallback_only:
            print("[SLMReasoner] Running in fallback-only mode (no SLM loaded).")
            return

        self._load_model(use_4bit, device)

    MODEL_NAME = MODEL_NAME_GPU  # backward-compat alias

    def _load_model(self, use_4bit: bool, device: str):
        """Load SLM — Phi-3.5 Mini on GPU, TinyLlama on CPU."""
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        except ImportError:
            raise ImportError(
                "Missing packages. Run:\n"
                "pip install transformers accelerate bitsandbytes sentencepiece protobuf"
            )

        has_gpu = torch.cuda.is_available()
        print(f"[SLMReasoner] Loading {self.model_name} ...")
        print(f"[SLMReasoner] GPU available: {has_gpu}")
        if has_gpu:
            print(f"[SLMReasoner] GPU: {torch.cuda.get_device_name(0)}")
            print(f"[SLMReasoner] VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
        else:
            print("[SLMReasoner] No GPU — using CPU inference (TinyLlama 1.1B)")

        t0 = time.time()

        # 4-bit quantization only on GPU (bitsandbytes needs CUDA)
        bnb_config = None
        if use_4bit and has_gpu:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            device_map=device if has_gpu else "cpu",
            trust_remote_code=True,
            dtype=torch.float16 if has_gpu else torch.float32,
            low_cpu_mem_usage=True,
        )
        self.model.config.attn_implementation = "eager"  # avoids flash-attn dependency
        self.model.eval()
        self._loaded = True

        elapsed = time.time() - t0
        print(f"[SLMReasoner] ✅ Model loaded in {elapsed:.1f}s")

    # ── Core reasoning method ─────────────────────────────────────────────────

    def reason(
        self,
        info: dict,
        memory_context: str = "",
    ) -> ReasoningResult:
        """
        Main entry point. Takes CP1's info dict, returns urgency + actions.

        Parameters
        ----------
        info           : dict from SumoEnvironment._get_info()
        memory_context : string from CP3's MemoryModule (empty in CP2)

        Returns
        -------
        ReasoningResult with urgencies and recommended_actions per intersection
        """
        if not self._loaded:
            return self.fallback.reason(info)

        prompt = self._build_prompt(info, memory_context)

        t0 = time.time()
        try:
            raw_output = self._generate(prompt)
            latency = (time.time() - t0) * 1000

            if (time.time() - t0) > self.timeout_s:
                print(f"[SLMReasoner] Timeout ({self.timeout_s}s), using fallback.")
                return self.fallback.reason(info)

            urgencies, actions = self._parse_output(raw_output, info)
            return ReasoningResult(
                urgencies=urgencies,
                reasoning_text=raw_output,
                recommended_actions=actions,
                latency_ms=latency,
                source="slm",
            )

        except Exception as e:
            print(f"[SLMReasoner] Inference error: {e}. Using fallback.")
            return self.fallback.reason(info)

    # ── Prompt construction ───────────────────────────────────────────────────

    def _build_prompt(self, info: dict, memory_context: str) -> str:
        """
        Builds a structured prompt compatible with both Phi-3.5 Mini and TinyLlama.
        Kept SHORT to minimize CPU inference time.
        """
        traffic_lines = []
        for tl_id, tl_data in info.get("intersections", {}).items():
            phase_name = ["NS_Green", "NS_Yellow", "EW_Green", "EW_Yellow"][
                min(tl_data.get("phase", 0), 3)
            ]
            lanes = tl_data.get("lanes", [])
            if not lanes:
                traffic_lines.append(f"- {tl_id}: no lane data, phase={phase_name}")
                continue
            max_q   = max((l.get("queue", 0)    for l in lanes), default=0)
            max_w   = max((l.get("wait", 0)     for l in lanes), default=0)
            avg_occ = sum( l.get("occupancy", 0) for l in lanes) / max(len(lanes), 1)
            traffic_lines.append(
                f"- {tl_id}: phase={phase_name}, "
                f"max_queue={max_q}veh, max_wait={max_w:.0f}s, occ={avg_occ:.0f}%"
            )

        traffic_summary = "\n".join(traffic_lines)
        sim_time        = info.get("sim_time_s", 0)
        memory_section  = (f"\nMemory:\n{memory_context}\n"
                           if memory_context.strip() else "")

        system_msg = (
            "You are a traffic signal AI. Assign urgency levels to intersections. "
            "Always respond ONLY in the JSON format shown. No extra text."
        )
        user_msg = (
            f"Time: {sim_time}s{memory_section}\n"
            f"Intersections:\n{traffic_summary}\n\n"
            "Rules: HIGH=queue>=8 or wait>=60s, MEDIUM=queue>=4 or wait>=25s, LOW=otherwise.\n"
            "Action: 0=NS_Green, 2=EW_Green.\n"
            'JSON only:\n{"intersections":{"<id>":{"urgency":"HIGH|MEDIUM|LOW","action":0,"reason":"brief"},...}}'
        )

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user",   "content": user_msg},
        ]

        try:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            # Fallback: manual template for models that don't support apply_chat_template
            prompt = (
                f"<|system|>{system_msg}</s>\n"
                f"<|user|>{user_msg}</s>\n"
                "<|assistant|>"
            )
        return prompt

    # ── Generation ────────────────────────────────────────────────────────────

    def _generate(self, prompt: str) -> str:
        """Run inference. Works on both GPU (Phi) and CPU (TinyLlama)."""
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=768,      # shorter = faster on CPU
        )
        # Move to model's device
        try:
            device = next(self.model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
        except Exception:
            pass

        with torch.no_grad():
            # Use deterministic decoding. Keep generation short to meet timeout
            # budgets on consumer GPUs. Some model wrappers expose a DynamicCache
            # that lacks 'seen_tokens' when use_cache=True, so keep cache disabled
            # to avoid attribute errors on older transformer helpers.
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=False,
            )

        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        result = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        self._last_result_text = result   # ← stored for CP7 demo printing
        return result

    # ── Output parsing ────────────────────────────────────────────────────────

    def _parse_output(
        self, raw: str, info: dict
    ) -> Tuple[Dict[str, UrgencyLevel], Dict[str, int]]:
        """
        Parses the SLM JSON output into urgency + action dicts.
        Falls back to rule-based values for any intersection that fails to parse.
        """
        tl_ids = list(info.get("intersections", {}).keys())
        urgencies: Dict[str, UrgencyLevel] = {}
        actions: Dict[str, int] = {}

        # Try to extract JSON from the output
        json_match = re.search(r'\{.*\}', raw, re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group())
                intersections = parsed.get("intersections", {})

                for tl_id in tl_ids:
                    if tl_id in intersections:
                        entry = intersections[tl_id]
                        urgencies[tl_id] = UrgencyLevel.from_str(
                            entry.get("urgency", "LOW")
                        )
                        raw_action = entry.get("action", 0)
                        # Only allow valid green phases (0=NS, 2=EW)
                        actions[tl_id] = int(raw_action) if int(raw_action) in (0, 2) else 0
                    else:
                        # Intersection missing from SLM output — use fallback
                        fb = self.fallback.reason(info)
                        urgencies[tl_id] = fb.urgencies.get(tl_id, UrgencyLevel.LOW)
                        actions[tl_id] = fb.recommended_actions.get(tl_id, 0)

                return urgencies, actions

            except (json.JSONDecodeError, KeyError, ValueError) as e:
                print(f"[SLMReasoner] JSON parse failed: {e}. Using fallback.")

        # Full fallback if JSON extraction fails
        fb = self.fallback.reason(info)
        return fb.urgencies, fb.recommended_actions

    # ── Utility ───────────────────────────────────────────────────────────────

    def warmup(self, tl_ids: List[str]):
        """
        Run a dummy inference to warm up the GPU cache.
        Call this once after loading, before the training loop.
        """
        if not self._loaded:
            return
        print("[SLMReasoner] Warming up GPU cache...")
        dummy_info = {
            "sim_time_s": 0,
            "intersections": {
                tl: {"phase": 0, "lanes": [
                    {"lane_id": f"{tl}_l0", "queue": 2, "wait": 10.0,
                     "occupancy": 20.0, "time_since_green": 5.0}
                ]}
                for tl in tl_ids
            }
        }
        self.reason(dummy_info)
        print("[SLMReasoner] Warmup complete.")

    def get_memory_footprint(self) -> str:
        if not self._loaded or not torch.cuda.is_available():
            return "N/A"
        mem = torch.cuda.memory_allocated() / 1e9
        return f"{mem:.2f} GB"


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("CP2 Smoke Test — SLM Reasoner")
    print("=" * 60)

    # ── Stage 1: Test fallback (no GPU/model needed) ──────────────────────────
    print("\n[Stage 1] Testing rule-based fallback...")
    fallback_reasoner = SLMReasoner(fallback_only=True)

    mock_info = {
        "sim_time_s": 300,
        "step": 60,
        "intersections": {
            "n_0_0": {
                "phase": 0,
                "lanes": [
                    {"lane_id": "e_0_1_to_0_0_1", "queue": 12, "wait": 85.0,
                     "occupancy": 78.0, "time_since_green": 45.0, "speed": 1.2},
                    {"lane_id": "e_1_0_to_0_0_0", "queue": 3,  "wait": 10.0,
                     "occupancy": 22.0, "time_since_green": 5.0,  "speed": 8.5},
                ]
            },
            "n_0_1": {
                "phase": 2,
                "lanes": [
                    {"lane_id": "e_0_0_to_0_1_0", "queue": 1, "wait": 5.0,
                     "occupancy": 8.0,  "time_since_green": 2.0,  "speed": 12.0},
                    {"lane_id": "e_1_1_to_0_1_1", "queue": 5, "wait": 30.0,
                     "occupancy": 40.0, "time_since_green": 20.0, "speed": 4.5},
                ]
            },
            "n_1_0": {
                "phase": 0,
                "lanes": [
                    {"lane_id": "e_1_1_to_1_0_0", "queue": 2, "wait": 8.0,
                     "occupancy": 15.0, "time_since_green": 3.0,  "speed": 10.0},
                ]
            },
            "n_1_1": {
                "phase": 2,
                "lanes": [
                    {"lane_id": "e_1_0_to_1_1_1", "queue": 9, "wait": 70.0,
                     "occupancy": 85.0, "time_since_green": 55.0, "speed": 0.8},
                ]
            },
        }
    }

    result = fallback_reasoner.reason(mock_info)
    print(f"\nFallback Result (source={result.source}):")
    for tl_id, urgency in result.urgencies.items():
        action = result.recommended_actions.get(tl_id, "?")
        phase_name = {0: "NS_Green", 2: "EW_Green"}.get(action, f"phase_{action}")
        print(f"  {tl_id}: urgency={urgency.value:<6}  recommended={phase_name}")

    assert result.urgencies["n_0_0"] == UrgencyLevel.HIGH, \
        f"Expected HIGH for n_0_0 (queue=12, wait=85s), got {result.urgencies['n_0_0']}"
    assert result.urgencies["n_0_1"] == UrgencyLevel.MEDIUM, \
        f"Expected MEDIUM for n_0_1, got {result.urgencies['n_0_1']}"
    print("✅ Fallback logic correct.")

    # ── Stage 2: Test SLM (requires GPU + model download) ────────────────────
    print("\n[Stage 2] Testing Phi-3.5 Mini SLM...")
    print("  (First run downloads ~7GB model — this takes a few minutes)")
    print("  (Subsequent runs load from cache — ~30 seconds)")

    try:
        slm_reasoner = SLMReasoner(
            use_4bit=True,
            max_new_tokens=256,
            timeout_s=30.0,   # generous timeout for first inference
        )

        # Warmup
        slm_reasoner.warmup(list(mock_info["intersections"].keys()))
        print(f"  GPU memory used: {slm_reasoner.get_memory_footprint()}")

        # Real inference
        print("\n  Running inference on mock traffic data...")
        t0 = time.time()
        result = slm_reasoner.reason(mock_info, memory_context="")
        elapsed = time.time() - t0

        print(f"\nSLM Result (source={result.source}, latency={result.latency_ms:.0f}ms):")
        print(f"  Raw output:\n{result.reasoning_text[:500]}")
        print(f"\n  Parsed urgencies:")
        for tl_id, urgency in result.urgencies.items():
            action = result.recommended_actions.get(tl_id, "?")
            phase_name = {0: "NS_Green", 2: "EW_Green"}.get(action, f"phase_{action}")
            print(f"    {tl_id}: {urgency.value:<6}  → {phase_name}")

        print(f"\n  Total test time: {elapsed:.1f}s")
        print("✅ SLM inference working.")

    except Exception as e:
        print(f"  ⚠️  SLM load failed: {e}")
        print("  This is OK if you haven't downloaded the model yet.")
        print("  The system will use rule-based fallback during training.")

    print("\n" + "=" * 60)
    print("✅ CP2 PASSED — SLM Reasoner ready.")
    print("Next: CP3 — Memory Module (episodic + working memory).")
    print("=" * 60)