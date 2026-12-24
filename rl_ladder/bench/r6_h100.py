"""R6 Disaggregated Async Streaming sweep runner (dry-run, local 1-GPU HTTP, 4x H100)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from rl_ladder.async_engine.live_pool import run_live_policy_round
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
    grid = [
        run_async_dry_run(lengths, batch_size=10, max_staleness=d, straggler_policy=p, chunk_tokens=256, num_steps=12)
        for d in deltas
        for p in policies
    ]
    report = {
        "rung": "R6", "mode": "dry_run",
        "topology_target": "4x H100 (3 Rollout + 1 Trainer) + 1+1 check",
        "command": " ".join(sys.argv), "env": capture_env_info(), "sweep": grid,
    }
    _save_json(report, out_path)
    return report


def _wait_server_ready(url: str, timeout_s: float = 180.0) -> None:
    """Poll vLLM /health until HTTP 200 or timeout."""
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            r = httpx.get(f"{url}/health", timeout=2.0)
            if r.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"vLLM server at {url} did not become ready within {timeout_s}s")


def _spawn_vllm_server(model: str, port: int, gpu_id: int, gpu_util: float) -> subprocess.Popen[Any]:
    """Launch a vLLM OpenAI HTTP server bound to gpu_id."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model, "--port", str(port), "--dtype", "bfloat16",
        "--gpu-memory-utilization", str(gpu_util), "--max-model-len", "2560",
        "--enable-prefix-caching", "--disable-log-requests",
    ]
    return subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run_live_http_policies(
    model: str, rollout_gpus: list[int], gpu_util: float, out_path: str | Path
) -> dict[str, Any]:
    """Boot live vLLM HTTP server(s) and benchmark wait vs /abort vs partial rollouts."""
    base_port = 18720
    procs = [_spawn_vllm_server(model, base_port + i, g, gpu_util) for i, g in enumerate(rollout_gpus)]
    urls = [f"http://127.0.0.1:{base_port + i}" for i in range(len(rollout_gpus))]
    try:
        for u in urls:
            _wait_server_ready(u)
        samples = generate_bimodal_batch(10, seed=0, short_len=256, long_len=2048)
        prompts, lengths = [s.prompt for s in samples], [s.target_tokens for s in samples]
        results = {
            pol: asyncio.run(run_live_policy_round(urls, model, prompts, lengths, policy=pol, chunk_tokens=512))
            for pol in ("wait", "abort", "partial")
        }
        report = {
            "rung": "R6", "mode": "live_http", "model": model, "rollout_gpus": rollout_gpus,
            "command": " ".join(sys.argv), "env": capture_env_info(), "policies": results,
        }
        _save_json(report, out_path)
        return report
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait(timeout=15)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="R6 disaggregated async sweep")
    p.add_argument("--mode", choices=["dry-run", "local-gpu", "live"], default="dry-run")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--rollout-gpus", default="0")
    p.add_argument("--trainer-gpu", type=int, default=0)
    p.add_argument("--gpu-util", type=float, default=0.65)
    p.add_argument("--delta", type=int, default=2)
    p.add_argument("--policy", choices=["wait", "abort", "partial"], default="partial")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--out", default="results/r6_dry_run_sweep.json")
    return p.parse_args()


def main() -> None:
    """CLI entrypoint for R6 dry-run, local 1-GPU HTTP test, and 4x H100 live mode."""
    args = _parse_args()
    if args.mode == "dry-run":
        print(json.dumps(run_dry_run_sweep(out_path=args.out)["sweep"], indent=2))
        return
    gpus = [int(g) for g in args.rollout_gpus.split(",") if g.strip()]
    rep = run_live_http_policies(args.model, gpus, args.gpu_util, args.out)
    print(json.dumps(rep["policies"], indent=2))


if __name__ == "__main__":
    main()
