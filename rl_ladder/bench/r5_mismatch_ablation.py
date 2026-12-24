"""R4/R5 mismatch forensics: precision matrix + 5-way Countdown-4 ablation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rl_ladder.bench.colocated_runner import run_colocated_countdown, run_colocated_synthetic
from rl_ladder.bench.profiler import capture_env_info
from rl_ladder.bench.runner import _save_json
from rl_ladder.config import RLConfig

R5_ARMS: dict[str, dict[str, Any]] = {
    "grpo_fp8": dict(rollout_dtype="fp8", train_dtype="bf16", loss_mode="grpo", fp32_lm_head=False),
    "fp32_tis_fp8": dict(rollout_dtype="fp8", train_dtype="bf16", loss_mode="tis", fp32_lm_head=True),
    "cispo_fp8": dict(rollout_dtype="fp8", train_dtype="bf16", loss_mode="cispo", fp32_lm_head=True),
    "gspo_fp8": dict(rollout_dtype="fp8", train_dtype="bf16", loss_mode="gspo", fp32_lm_head=True),
    "fp16_control": dict(rollout_dtype="fp16", train_dtype="fp16", loss_mode="grpo", fp32_lm_head=True),
}


def run_r5_arm(
    arm_name: str,
    steps: int = 12,
    sleep_mode: str = "none",
    gpu_util: float = 0.45,
    out_dir: str | Path = "results",
) -> dict[str, Any]:
    """Run one R5 mismatch-forensics arm on fixed-seed Countdown-4."""
    if arm_name not in R5_ARMS:
        raise ValueError(f"Unknown R5 arm {arm_name!r}; choose from {list(R5_ARMS)}")
    overrides = dict(R5_ARMS[arm_name])
    cfg = RLConfig.for_rung(
        "R5",
        sync_method="lora",
        sleep_mode=sleep_mode,
        gpu_memory_utilization=gpu_util,
        **overrides,
    )
    out_path = Path(out_dir) / f"r5_{arm_name}_countdown.json"
    return run_colocated_countdown(cfg, steps=steps, out_path=out_path)


def merge_r5_summary(out_dir: str | Path = "results") -> dict[str, Any]:
    """Combine all completed R5 arm JSONs into one side-by-side forensics table."""
    base = Path(out_dir)
    rows: dict[str, Any] = {}
    for arm in R5_ARMS:
        path = base / f"r5_{arm}_countdown.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        steps = data["steps"]
        rows[arm] = {
            "config": R5_ARMS[arm],
            "median_step_s": data["median_4bucket"]["seconds"]["total"],
            "summary": data["summary"],
            "final_format_rate": steps[-1]["valid_format_rate"],
            "mean_grad_norm": round(sum(s["train"]["grad_norm"] for s in steps) / len(steps), 4),
        }
    report = {
        "rung": "R5",
        "experiment": "5way_mismatch_forensics",
        "command": " ".join(sys.argv),
        "env": capture_env_info(),
        "arms": rows,
    }
    _save_json(report, base / "r5_mismatch_summary.json")
    return report


def main() -> None:
    """CLI entrypoint supporting clean single-arm runs + final summary merge."""
    p = argparse.ArgumentParser(description="R5 5-way mismatch forensics runner")
    p.add_argument("--arm", choices=[*R5_ARMS.keys(), "merge", "r4_fp8_kv"], required=True)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--sleep", default="none")
    p.add_argument("--gpu-util", type=float, default=0.45)
    args = p.parse_args()
    if args.arm == "merge":
        print(json.dumps(merge_r5_summary(), indent=2))
        return
    if args.arm == "r4_fp8_kv":
        cfg = RLConfig.for_rung(
            "R4", sync_method="lora", rollout_dtype="fp8_kv",
            sleep_mode=args.sleep, gpu_memory_utilization=args.gpu_util,
        )
        rep = run_colocated_synthetic(cfg, out_path="results/r4_fp8_kv_synthetic.json")
        print("R4_FP8_KV_SYNTH:", json.dumps(rep["median_4bucket"], indent=2))
        return
    rep = run_r5_arm(args.arm, steps=args.steps, sleep_mode=args.sleep, gpu_util=args.gpu_util)
    print(args.arm.upper(), json.dumps(rep["summary"], indent=2))


if __name__ == "__main__":
    main()
