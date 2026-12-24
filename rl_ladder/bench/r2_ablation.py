"""R2 ablation: LoRA Without Regret (10x LR, all 7 linears) vs FullFT on Qwen3-0.6B."""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from typing import Any

import torch

from rl_ladder.bench.profiler import capture_env_info
from rl_ladder.bench.runner import _save_json, run_r0_countdown
from rl_ladder.config import RLConfig


def run_lora_vs_fullft_parity(
    steps: int = 12,
    out_path: str | Path = "results/r2_qwen3_0p6b_lora_vs_fullft.json",
) -> dict[str, Any]:
    """Compare FullFT (lr=1e-5) vs LoRA Without Regret (r=16, 7 linears, lr=1e-4)."""
    cfg_full = RLConfig.for_rung(
        "R2",
        model_name="Qwen/Qwen3-0.6B",
        rollout_backend="hf",
        sleep_mode="none",
        sync_method="none",
        lora_enabled=False,
        lr=1e-5,
        max_new_tokens=160,
        fp32_lm_head=True,
    )
    cfg_lora = cfg_full.with_overrides(lora_enabled=True, lora_rank=16, lora_alpha=32.0, lr=1e-4)
    full_rep = _run_and_clear(cfg_full, steps, "results/r2_0p6b_fullft_countdown.json")
    lora_rep = _run_and_clear(cfg_lora, steps, "results/r2_0p6b_lora_countdown.json")
    report = {
        "rung": "R2",
        "experiment": "lora_without_regret_vs_fullft",
        "model": "Qwen/Qwen3-0.6B",
        "command": " ".join(sys.argv),
        "env": capture_env_info(),
        "fullft": _extract_compact(full_rep),
        "lora_r16_all7_10x_lr": _extract_compact(lora_rep),
    }
    _save_json(report, out_path)
    return report


def _run_and_clear(cfg: RLConfig, steps: int, path: str) -> dict[str, Any]:
    """Run one Countdown-4 canary and free CUDA VRAM before the next arm."""
    rep = run_r0_countdown(cfg, steps=steps, out_path=path)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rep


def _extract_compact(rep: dict[str, Any]) -> dict[str, Any]:
    """Pull key VRAM, timing, reward, and KL metrics from a canary report."""
    steps = rep["steps"]
    peak_vram = max(s["train"]["peak_vram_mib"] for s in steps)
    mean_train_s = sum(s["train"]["step_s"] for s in steps) / len(steps)
    return {
        "lr": rep["config"]["lr"],
        "lora_enabled": rep["config"]["lora_enabled"],
        "peak_vram_mib": round(peak_vram, 1),
        "mean_train_step_s": round(mean_train_s, 4),
        "pad_waste_frac": steps[0]["train"]["pad_waste_frac"],
        "summary": rep["summary"],
        "format_curve": [s["valid_format_rate"] for s in steps],
        "reward_curve": [s["mean_reward"] for s in steps],
    }


def main() -> None:
    """CLI entrypoint for R2 LoRA vs FullFT parity check."""
    rep = run_lora_vs_fullft_parity()
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
