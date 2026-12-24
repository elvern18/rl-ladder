"""Unified rung benchmark runner: 3-seed synthetic 4-bucket + Countdown-4 canary."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from rl_ladder.bench.profiler import FourBucketProfiler, StepBreakdown, aggregate_breakdowns, capture_env_info
from rl_ladder.config import RLConfig
from rl_ladder.rollout.hf_rollout import HFRolloutEngine, format_chat_prompt
from rl_ladder.tasks.countdown import format_countdown_prompt, generate_countdown_split, verify_countdown
from rl_ladder.tasks.synthetic import generate_bimodal_batch
from rl_ladder.trainer.loop import RLTrainer


def run_r0_synthetic(
    cfg: RLConfig,
    seeds: tuple[int, ...] = (0, 1, 2),
    num_samples: int = 10,
    short_len: int = 256,
    long_len: int = 2048,
    prediction: dict[str, Any] | None = None,
    out_path: str | Path = "results/r0_synthetic.json",
) -> dict[str, Any]:
    """Measure R0 naive HF baseline on 3-seed bimodal synthetic workload."""
    trainer = RLTrainer(cfg)
    rollout = HFRolloutEngine(trainer.model, trainer.tokenizer)
    _warmup_hf(rollout, trainer)
    per_seed, breakdowns = [], []
    for seed in seeds:
        row, bd = _run_one_synthetic_seed(trainer, rollout, cfg, seed, num_samples, short_len, long_len)
        per_seed.append(row)
        breakdowns.append(bd)
    median_bd = aggregate_breakdowns(breakdowns)
    report = {
        "rung": cfg.rung, "workload": "bimodal_synthetic", "command": " ".join(sys.argv),
        "prediction": prediction or {}, "config": cfg.to_dict(), "env": capture_env_info(),
        "trainable_params": trainer.trainable_params, "total_params": trainer.total_params,
        "per_seed": per_seed, "median_4bucket": median_bd.to_dict(),
        "median_step_s": round(median_bd.total_s, 3),
    }
    _save_json(report, out_path)
    return report


def _warmup_hf(rollout: HFRolloutEngine, trainer: RLTrainer) -> None:
    """One tiny warmup step so CUDA kernels and allocators are hot."""
    g = trainer.cfg.group_size
    prompts = [format_chat_prompt(trainer.tokenizer, "Say hello.")] * g
    batch = rollout.generate(prompts, max_new_tokens=16, temperature=1.0, exact_lengths=[16] * g)
    trainer.train_step(batch.trajectories, rewards=[float(i % 2) for i in range(g)], micro_batch_size=g)


def _run_one_synthetic_seed(
    trainer: RLTrainer,
    rollout: HFRolloutEngine,
    cfg: RLConfig,
    seed: int,
    num_samples: int,
    short_len: int,
    long_len: int,
) -> tuple[dict[str, Any], StepBreakdown]:
    """Run one timed synthetic RL step for a given seed."""
    torch.manual_seed(seed)
    samples = generate_bimodal_batch(num_samples, seed=seed, short_len=short_len, long_len=long_len)
    prompts = [format_chat_prompt(trainer.tokenizer, s.prompt) for s in samples]
    lengths = [s.target_tokens for s in samples]
    prof = FourBucketProfiler()
    batch = rollout.generate(prompts, max_new_tokens=long_len, temperature=cfg.temperature, exact_lengths=lengths)
    prof.split_rollout_bubble(batch.wall_s, lengths)
    rewards = [float(i % 2) for i in range(num_samples)]
    with prof.record("train"):
        prev_g = trainer.cfg.group_size
        trainer.cfg = trainer.cfg.with_overrides(group_size=num_samples)
        tr_res = trainer.train_step(batch.trajectories, rewards)
        trainer.cfg = trainer.cfg.with_overrides(group_size=prev_g)
    bd = prof.snapshot()
    row = {
        "seed": seed, "generated_tokens": batch.total_generated_tokens,
        "rollout_tok_per_s": round(batch.total_generated_tokens / max(batch.wall_s, 1e-6), 2),
        "four_bucket": bd.to_dict(), "train": asdict(tr_res),
    }
    return row, bd


def run_r0_countdown(
    cfg: RLConfig,
    steps: int = 12,
    prediction: dict[str, Any] | None = None,
    out_path: str | Path = "results/r0_countdown.json",
) -> dict[str, Any]:
    """Measure R0 naive HF baseline on fixed-seed Countdown-4 RLVR canary."""
    torch.manual_seed(cfg.seed)
    trainer = RLTrainer(cfg)
    rollout = HFRolloutEngine(trainer.model, trainer.tokenizer)
    puzzles = generate_countdown_split("train", steps * cfg.batch_prompts, seed=cfg.seed)
    history, breakdowns = [], []
    for step_idx in range(steps):
        chunk = puzzles[step_idx * cfg.batch_prompts : (step_idx + 1) * cfg.batch_prompts]
        row, bd = _run_countdown_step(trainer, rollout, cfg, step_idx, chunk)
        history.append(row)
        breakdowns.append(bd)
    report = {
        "rung": cfg.rung,
        "workload": "countdown4_canary",
        "command": " ".join(sys.argv),
        "prediction": prediction or {},
        "config": cfg.to_dict(),
        "env": capture_env_info(),
        "steps": history,
        "median_4bucket": aggregate_breakdowns(breakdowns).to_dict(),
        "summary": _summarize_canary(history),
    }
    _save_json(report, out_path)
    return report


def _run_countdown_step(
    trainer: RLTrainer,
    rollout: HFRolloutEngine,
    cfg: RLConfig,
    step_idx: int,
    chunk: list[Any],
) -> tuple[dict[str, Any], StepBreakdown]:
    """Execute one Countdown-4 RL step (G rollouts/prompt, verify, update)."""
    prompts = [format_chat_prompt(trainer.tokenizer, format_countdown_prompt(p)) for p in chunk for _ in range(cfg.group_size)]
    expanded_puzzles = [p for p in chunk for _ in range(cfg.group_size)]
    prof = FourBucketProfiler()
    batch = rollout.generate(prompts, max_new_tokens=cfg.max_new_tokens, temperature=cfg.temperature)
    lengths = [t.response_len for t in batch.trajectories]
    prof.split_rollout_bubble(batch.wall_s, lengths)
    verdicts = [verify_countdown(t.response_text, p) for t, p in zip(batch.trajectories, expanded_puzzles, strict=True)]
    rewards = [v.reward for v in verdicts]
    with prof.record("train"):
        tr_res = trainer.train_step(batch.trajectories, rewards)
    bd = prof.snapshot()
    row = {
        "step": step_idx,
        "mean_reward": round(sum(rewards) / len(rewards), 4),
        "exact_rate": round(sum(v.exact_match for v in verdicts) / len(verdicts), 4),
        "valid_format_rate": round(sum(v.valid_format for v in verdicts) / len(verdicts), 4),
        "mean_resp_len": round(sum(lengths) / len(lengths), 1),
        "four_bucket": bd.to_dict(),
        "train": asdict(tr_res),
    }
    return row, bd


def _summarize_canary(history: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize early vs late reward, exact rate, and mismatch telemetry."""
    k = max(1, len(history) // 3)
    early, late = history[:k], history[-k:]
    return {
        "early_mean_reward": round(sum(h["mean_reward"] for h in early) / len(early), 4),
        "late_mean_reward": round(sum(h["mean_reward"] for h in late) / len(late), 4),
        "overall_exact_rate": round(sum(h["exact_rate"] for h in history) / len(history), 4),
        "mean_abs_logp_diff": round(sum(h["train"]["mean_abs_logp_diff"] for h in history) / len(history), 6),
        "max_rho_observed": round(max(h["train"]["max_rho"] for h in history), 4),
        "mean_k3_kl": round(sum(h["train"]["k3_kl"] for h in history) / len(history), 6),
        "mean_clip_frac": round(sum(h["train"]["clip_frac"] for h in history) / len(history), 4),
    }


def _save_json(payload: dict[str, Any], path: str | Path) -> None:
    """Persist JSON benchmark report with parent dir creation."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2))


def main() -> None:
    """CLI entrypoint for R0 synthetic + Countdown-4 benchmarks."""
    parser = argparse.ArgumentParser(description="Run rl-ladder R0 benchmark")
    parser.add_argument("--workload", choices=["synthetic", "countdown", "both"], default="both")
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--fullft", action="store_true")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--tag", default="r0")
    args = parser.parse_args()
    cfg = RLConfig.for_rung(
        "R0",
        model_name=args.model,
        lora_enabled=not args.fullft,
        lr=1e-5 if args.fullft else 1e-4,
    )
    if args.workload in ("synthetic", "both"):
        rep = run_r0_synthetic(cfg, out_path=f"results/{args.tag}_synthetic.json")
        print("SYNTHETIC:", json.dumps(rep["median_4bucket"], indent=2))
    if args.workload in ("countdown", "both"):
        rep = run_r0_countdown(cfg, steps=args.steps, out_path=f"results/{args.tag}_countdown.json")
        print("COUNTDOWN:", json.dumps(rep["summary"], indent=2))


if __name__ == "__main__":
    main()
