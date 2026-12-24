"""R6 Disaggregated Async Streaming sweep runner (local dry-run + 4x H100 live)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rl_ladder.async_engine.orchestrator import run_async_dry_run
from rl_ladder.bench.profiler import capture_env_info
from rl_ladder.bench.runner import _save_json
from rl_ladder.tasks.synthetic import generate_bimodal_batch


def run_dry_run_sweep(
    deltas: tuple[int, ...] = (0, 1, 2, 4),
    policies: tuple[str, ...] = ("wait", "abort", "partial"),
    out_path: str | Path = "results/r6_dry_run_sweep.json",
) -> dict[str, Any]:
    """Run deterministic local dry-run across Delta={0,1,2,4} x {wait,abort,partial}."""
    samples = generate_bimodal_batch(20, seed=0, short_len=256, long_len=2048)
    lengths = [s.target_tokens for s in samples]
    grid: list[dict[str, Any]] = []
    for delta in deltas:
        for policy in policies:
            res = run_async_dry_run(
                lengths=lengths,
                batch_size=10,
                max_staleness=delta,
                straggler_policy=policy,
                chunk_tokens=256,
                num_steps=12,
            )
            grid.append(res)
    report = {
        "rung": "R6",
        "mode": "dry_run",
        "topology_target": "4x H100 (3 Rollout + 1 Trainer) + 1+1 check",
        "command": " ".join(sys.argv),
        "env": capture_env_info(),
        "sweep": grid,
    }
    _save_json(report, out_path)
    return report


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for R6 disaggregated async runner."""
    p = argparse.ArgumentParser(description="R6 disaggregated async sweep")
    p.add_argument("--mode", choices=["dry-run", "live"], default="dry-run")
    p.add_argument("--rollout-gpus", default="0,1,2")
    p.add_argument("--trainer-gpu", type=int, default=3)
    p.add_argument("--delta", type=int, default=2)
    p.add_argument("--policy", choices=["wait", "abort", "partial"], default="partial")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--out", default="results/r6_dry_run_sweep.json")
    return p.parse_args()


def main() -> None:
    """CLI entrypoint for R6 local dry-run and 4x H100 live mode."""
    args = _parse_args()
    if args.mode == "dry-run":
        rep = run_dry_run_sweep(out_path=args.out)
        print(json.dumps(rep["sweep"], indent=2))
        return
    import torch

    n_gpus = torch.cuda.device_count()
    roll_gpus = [int(g) for g in args.rollout_gpus.split(",") if g.strip()]
    needed = len(roll_gpus) + 1
    if n_gpus < needed:
        raise RuntimeError(f"R6 live mode needs {needed} GPUs (rollout={roll_gpus}, trainer={args.trainer_gpu}), found {n_gpus}")
    raise NotImplementedError("Live 4x H100 execution launches only after user approves H100 burst")


if __name__ == "__main__":
    main()
