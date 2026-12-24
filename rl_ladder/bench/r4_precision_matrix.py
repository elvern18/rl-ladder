"""Controlled single-step precision mismatch matrix (FP16 vs BF16 vs FP8 vs FP8-KV)."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

from rl_ladder.bench.profiler import capture_env_info
from rl_ladder.bench.runner import _save_json
from rl_ladder.config import RLConfig
from rl_ladder.rollout.hf_rollout import format_chat_prompt
from rl_ladder.rollout.vllm_rollout import VLLMRolloutEngine
from rl_ladder.tasks.countdown import format_countdown_prompt, generate_countdown_split
from rl_ladder.trainer.loop import RLTrainer

PRECISION_ARMS: dict[str, tuple[str, str]] = {
    "fp16": ("fp16", "fp16"),
    "bf16": ("bf16", "bf16"),
    "fp8": ("fp8", "bf16"),
    "fp8_kv": ("fp8_kv", "bf16"),
}


def measure_precision_arm(arm: str, model_name: str = "Qwen/Qwen3-1.7B") -> dict[str, Any]:
    """Generate 16 identical Countdown-4 prompts in vLLM and score mismatch on PyTorch."""
    roll_dt, train_dt = PRECISION_ARMS[arm]
    cfg = RLConfig.for_rung(
        "R4", model_name=model_name, rollout_dtype=roll_dt, train_dtype=train_dt,
        sync_method="none", sleep_mode="level2", gpu_memory_utilization=0.55,
        pack_sequences=True, chunked_logprob_size=256, fp32_lm_head=False, seed=0,
    )
    vllm_eng = VLLMRolloutEngine(cfg, max_model_len=1024)
    puzzles = generate_countdown_split("train", 4, seed=0)
    prompts = [format_chat_prompt(vllm_eng.tokenizer, format_countdown_prompt(p)) for p in puzzles for _ in range(4)]
    batch = vllm_eng.generate(prompts, max_new_tokens=160, temperature=1.0)
    vllm_eng.sleep(level=2)
    rewards = [float(i % 2) for i in range(len(prompts))]
    row = _score_trainer_modes(cfg, batch, rewards)
    del vllm_eng
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "arm": arm, "rollout_dtype": roll_dt, "train_dtype": train_dt,
        "generated_tokens": batch.total_generated_tokens,
        "rollout_wall_s": round(batch.wall_s, 3),
        "rollout_tok_per_s": round(batch.total_generated_tokens / max(batch.wall_s, 1e-6), 2),
        **row,
    }


def _score_trainer_modes(cfg: RLConfig, batch: Any, rewards: list[float]) -> dict[str, Any]:
    """Compare BF16/FP16 LM head vs FP32 LM head AND epoch-1 vs epoch-2 (mu=2) drift."""
    trainer = RLTrainer(cfg)
    r_native = trainer.train_step(batch.trajectories, rewards)
    trainer.cfg = trainer.cfg.with_overrides(fp32_lm_head=True)
    r_fp32_e2 = trainer.train_step(batch.trajectories, rewards)
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "epoch1_native_head": _pick_mismatch(r_native),
        "epoch2_fp32_head_mu2": _pick_mismatch(r_fp32_e2),
    }


def _pick_mismatch(res: Any) -> dict[str, float]:
    return {
        "mean_abs_logp_diff": res.mean_abs_logp_diff,
        "max_rho": res.max_rho,
        "p99_rho": res.p99_rho,
        "k3_kl": res.k3_kl,
        "clip_frac": res.clip_frac,
    }


def main() -> None:
    """CLI supporting clean per-arm execution + JSON accumulation."""
    p = argparse.ArgumentParser(description="Controlled FP16/BF16/FP8/FP8-KV mismatch matrix")
    p.add_argument("--arm", choices=list(PRECISION_ARMS.keys()), required=True)
    p.add_argument("--out", default="results/r4_precision_matrix.json")
    args = p.parse_args()
    out = Path(args.out)
    report = json.loads(out.read_text()) if out.exists() else {
        "experiment": "controlled_precision_mismatch_matrix",
        "command": " ".join(sys.argv), "env": capture_env_info(), "arms": {},
    }
    res = measure_precision_arm(args.arm)
    report["arms"][args.arm] = res
    _save_json(report, out)
    print(args.arm.upper(), json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
