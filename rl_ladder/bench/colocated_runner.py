"""Colocated 1-GPU vLLM 0.34.0 + PyTorch RLTrainer runner driving R1-R5."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from rl_ladder.bench.profiler import FourBucketProfiler, StepBreakdown, aggregate_breakdowns, capture_env_info
from rl_ladder.bench.runner import _save_json, _summarize_canary
from rl_ladder.config import RLConfig
from rl_ladder.rollout.hf_rollout import format_chat_prompt
from rl_ladder.rollout.vllm_rollout import VLLMRolloutEngine
from rl_ladder.sync.disk import sync_via_disk
from rl_ladder.sync.ipc import IPCWeightSyncer
from rl_ladder.sync.lora_sync import LoRAWeightSyncer
from rl_ladder.tasks.countdown import format_countdown_prompt, generate_countdown_split, verify_countdown
from rl_ladder.tasks.synthetic import generate_bimodal_batch
from rl_ladder.trainer.loop import RLTrainer, TrainStepResult


class ColocatedRLSession:
    """Coordinates colocated vLLM rollout + PyTorch trainer via sleep/wake & sync."""

    def __init__(self, cfg: RLConfig, max_model_len: int = 2560) -> None:
        self.cfg = cfg
        self.tmp_dir = Path(tempfile.mkdtemp(prefix=f"rl_ladder_{cfg.rung}_"))
        self.vllm = VLLMRolloutEngine(cfg, max_model_len=max_model_len)
        self.vllm.generate(["Warmup"], max_new_tokens=8, temperature=0.0)
        self.use_sleep = cfg.sleep_mode != "none"
        if self.use_sleep:
            self.vllm.sleep()
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(0.95)
        self.trainer = RLTrainer(cfg)
        self.lora_syncer = LoRAWeightSyncer(cfg, self.tmp_dir / "lora") if cfg.sync_method == "lora" else None
        self.ipc_syncer: IPCWeightSyncer | None = None
        self._prepare_for_rollout(initial=True)

    def _prepare_for_rollout(self, initial: bool = False) -> dict[str, Any]:
        """Sync weights from trainer into vLLM and wake vLLM for rollout."""
        t0 = time.perf_counter()
        details: dict[str, Any] = {}
        if self.cfg.sync_method == "lora" and self.lora_syncer is not None:
            metrics = self.lora_syncer.sync(self.trainer.model, self.vllm)
            details["sync_ms"] = round(metrics.wall_s * 1000.0, 2)
            details["payload_mib"] = round(metrics.payload_mib, 2)
            if self.use_sleep:
                self.trainer.offload_to_cpu()
                details["wake_ms"] = round(self.vllm.wake_up() * 1000.0, 2)
            details["total_sync_s"] = round(time.perf_counter() - t0, 4)
            return details
        if self.cfg.sync_method == "ipc":
            return self._sync_ipc(initial, t0)
        return self._sync_disk(initial, t0)

    def _sync_disk(self, initial: bool, t0: float) -> dict[str, Any]:
        """Offload trainer, wake weights, reload from disk (if not initial), wake KV."""
        ckpt_dir = self.tmp_dir / "ckpt"
        details: dict[str, Any] = {}
        if initial:
            self.trainer.offload_to_cpu()
            if self.use_sleep:
                self.vllm.wake_up(tags=["weights"])
                sync_via_disk(self.trainer.model, self.vllm, ckpt_dir)
                self.vllm.wake_up(tags=["kv_cache"])
            return {"total_sync_s": round(time.perf_counter() - t0, 4)}
        self.trainer.offload_to_cpu()
        wake_w = self.vllm.wake_up(tags=["weights"]) if self.use_sleep else 0.0
        metrics = sync_via_disk(self.trainer.model, self.vllm, ckpt_dir)
        wake_kv = self.vllm.wake_up(tags=["kv_cache"]) if self.use_sleep else 0.0
        details.update(metrics.details)
        details["payload_mib"] = round(metrics.payload_mib, 2)
        details["wake_weights_ms"] = round(wake_w * 1000.0, 2)
        details["wake_kv_ms"] = round(wake_kv * 1000.0, 2)
        details["total_sync_s"] = round(time.perf_counter() - t0, 4)
        return details

    def _sync_ipc(self, initial: bool, t0: float) -> dict[str, Any]:
        """Wake weights only (fits alongside trainer!), stream GPU->GPU, wake KV."""
        from rl_ladder.sync.ipc import sync_in_memory_gpu

        wake_w = self.vllm.wake_up(tags=["weights"]) if self.use_sleep else 0.0
        metrics = sync_in_memory_gpu(self.trainer.model, self.vllm)
        self.trainer.offload_to_cpu()
        wake_kv = self.vllm.wake_up(tags=["kv_cache"]) if self.use_sleep else 0.0
        return {
            "initial": initial,
            "ipc_ms": round(metrics.wall_s * 1000.0, 2),
            "payload_mib": round(metrics.payload_mib, 2),
            "wake_weights_ms": round(wake_w * 1000.0, 2),
            "wake_kv_ms": round(wake_kv * 1000.0, 2),
            "total_sync_s": round(time.perf_counter() - t0, 4),
        }

    def step_train_and_sync(
        self, trajectories: list[Any], rewards: list[float], prof: FourBucketProfiler
    ) -> tuple[TrainStepResult, dict[str, Any]]:
        """Sleep vLLM, reload trainer, run 1 train step, then sync back to vLLM."""
        sleep_s = 0.0
        with prof.record("weight_sync"):
            if self.use_sleep:
                sleep_s = self.vllm.sleep()
                self.trainer.reload_to_gpu()
        with prof.record("train"):
            tr_res = self.trainer.train_step(trajectories, rewards)
        with prof.record("weight_sync"):
            sync_info = self._prepare_for_rollout(initial=False)
        sync_info["sleep_ms"] = round(sleep_s * 1000.0, 2)
        return tr_res, sync_info

    def close(self) -> None:
        """Clean up temporary checkpoints and GPU resources."""
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        del self.trainer
        del self.vllm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_colocated_synthetic(
    cfg: RLConfig,
    seeds: tuple[int, ...] = (0, 1, 2),
    num_samples: int = 10,
    short_len: int = 256,
    long_len: int = 2048,
    out_path: str | Path = "results/r1_synthetic.json",
) -> dict[str, Any]:
    """Measure colocated vLLM rung on 3-seed bimodal synthetic workload."""
    session = ColocatedRLSession(cfg, max_model_len=long_len + 256)
    try:
        per_seed, breakdowns = [], []
        for seed in seeds:
            row, bd = _synthetic_seed(session, cfg, seed, num_samples, short_len, long_len)
            per_seed.append(row)
            breakdowns.append(bd)
        median_bd = aggregate_breakdowns(breakdowns)
        report = {
            "rung": cfg.rung, "workload": "bimodal_synthetic", "command": " ".join(sys.argv),
            "config": cfg.to_dict(), "env": capture_env_info(),
            "per_seed": per_seed, "median_4bucket": median_bd.to_dict(),
            "median_step_s": round(median_bd.total_s, 3),
        }
        _save_json(report, out_path)
        return report
    finally:
        session.close()


def _synthetic_seed(
    session: ColocatedRLSession, cfg: RLConfig, seed: int,
    num_samples: int, short_len: int, long_len: int,
) -> tuple[dict[str, Any], StepBreakdown]:
    """Run one timed colocated synthetic RL step."""
    torch.manual_seed(seed)
    samples = generate_bimodal_batch(num_samples, seed=seed, short_len=short_len, long_len=long_len)
    prompts = [format_chat_prompt(session.vllm.tokenizer, s.prompt) for s in samples]
    lengths = [s.target_tokens for s in samples]
    prof = FourBucketProfiler()
    batch = session.vllm.generate(prompts, max_new_tokens=long_len, temperature=cfg.temperature, exact_lengths=lengths)
    prof.split_rollout_bubble(batch.wall_s, lengths)
    rewards = [float(i % 2) for i in range(num_samples)]
    prev_g = session.trainer.cfg.group_size
    session.trainer.cfg = session.trainer.cfg.with_overrides(group_size=num_samples)
    tr_res, sync_info = session.step_train_and_sync(batch.trajectories, rewards, prof)
    session.trainer.cfg = session.trainer.cfg.with_overrides(group_size=prev_g)
    bd = prof.snapshot()
    return {
        "seed": seed, "generated_tokens": batch.total_generated_tokens,
        "rollout_tok_per_s": round(batch.total_generated_tokens / max(batch.wall_s, 1e-6), 2),
        "four_bucket": bd.to_dict(), "train": asdict(tr_res), "sync": sync_info,
    }, bd


def run_colocated_countdown(
    cfg: RLConfig,
    steps: int = 12,
    out_path: str | Path = "results/r1_countdown.json",
) -> dict[str, Any]:
    """Measure colocated vLLM rung on fixed-seed Countdown-4 RLVR canary."""
    torch.manual_seed(cfg.seed)
    session = ColocatedRLSession(cfg, max_model_len=1024)
    try:
        puzzles = generate_countdown_split("train", steps * cfg.batch_prompts, seed=cfg.seed)
        history, breakdowns = [], []
        for idx in range(steps):
            chunk = puzzles[idx * cfg.batch_prompts : (idx + 1) * cfg.batch_prompts]
            row, bd = _countdown_step(session, cfg, idx, chunk)
            history.append(row)
            breakdowns.append(bd)
        report = {
            "rung": cfg.rung, "workload": "countdown4_canary", "command": " ".join(sys.argv),
            "config": cfg.to_dict(), "env": capture_env_info(),
            "steps": history, "median_4bucket": aggregate_breakdowns(breakdowns).to_dict(),
            "summary": _summarize_canary(history),
        }
        _save_json(report, out_path)
        return report
    finally:
        session.close()


def _countdown_step(
    session: ColocatedRLSession, cfg: RLConfig, step_idx: int, chunk: list[Any]
) -> tuple[dict[str, Any], StepBreakdown]:
    """Run one colocated Countdown-4 RL step."""
    prompts = [format_chat_prompt(session.vllm.tokenizer, format_countdown_prompt(p)) for p in chunk for _ in range(cfg.group_size)]
    expanded = [p for p in chunk for _ in range(cfg.group_size)]
    prof = FourBucketProfiler()
    batch = session.vllm.generate(prompts, max_new_tokens=cfg.max_new_tokens, temperature=cfg.temperature)
    lengths = [t.response_len for t in batch.trajectories]
    prof.split_rollout_bubble(batch.wall_s, lengths)
    verdicts = [verify_countdown(t.response_text, p) for t, p in zip(batch.trajectories, expanded, strict=True)]
    tr_res, sync_info = session.step_train_and_sync(batch.trajectories, [v.reward for v in verdicts], prof)
    bd = prof.snapshot()
    return {
        "step": step_idx,
        "mean_reward": round(sum(v.reward for v in verdicts) / len(verdicts), 4),
        "exact_rate": round(sum(v.exact_match for v in verdicts) / len(verdicts), 4),
        "valid_format_rate": round(sum(v.valid_format for v in verdicts) / len(verdicts), 4),
        "mean_resp_len": round(sum(lengths) / len(lengths), 1),
        "four_bucket": bd.to_dict(), "train": asdict(tr_res), "sync": sync_info,
    }, bd


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for colocated vLLM rungs (R1-R5)."""
    p = argparse.ArgumentParser(description="Run colocated vLLM rl-ladder rung")
    p.add_argument("--rung", required=True)
    p.add_argument("--workload", choices=["synthetic", "countdown", "both"], default="both")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--sync", default=None)
    p.add_argument("--rollout-dtype", default=None)
    p.add_argument("--train-dtype", default=None)
    p.add_argument("--loss", default=None)
    p.add_argument("--fp32-lm-head", action="store_true")
    p.add_argument("--sleep", default=None)
    p.add_argument("--gpu-util", type=float, default=0.60)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--tag", required=True)
    return p.parse_args()


def main() -> None:
    """CLI entrypoint for colocated vLLM rungs (R1-R5)."""
    args = _parse_args()
    ov: dict[str, Any] = {"model_name": args.model, "gpu_memory_utilization": args.gpu_util}
    for k, v in [("sync_method", args.sync), ("rollout_dtype", args.rollout_dtype),
                 ("train_dtype", args.train_dtype), ("loss_mode", args.loss), ("sleep_mode", args.sleep)]:
        if v is not None:
            ov[k] = v
    if args.fp32_lm_head:
        ov["fp32_lm_head"] = True
    cfg = RLConfig.for_rung(args.rung, **ov)
    if args.workload in ("synthetic", "both"):
        rep = run_colocated_synthetic(cfg, out_path=f"results/{args.tag}_synthetic.json")
        print("SYNTHETIC:", json.dumps(rep["median_4bucket"], indent=2))
    if args.workload in ("countdown", "both"):
        rep = run_colocated_countdown(cfg, steps=args.steps, out_path=f"results/{args.tag}_countdown.json")
        print("COUNTDOWN:", json.dumps(rep["summary"], indent=2))


if __name__ == "__main__":
    main()
