"""Stage 0 GPU smoke check: vLLM 0.34.0 sleep(level=1 & level=2) + wake_up on WSL2."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from rl_ladder.bench.profiler import capture_env_info


def _vram_used_mib() -> int:
    """Query total GPU VRAM used via nvidia-smi (captures vLLM subprocesses too)."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    )
    return int(out.strip().splitlines()[0])


def _sample_once(llm: Any, prompt: str) -> tuple[list[int], list[float], float]:
    """Run one deterministic generation and return (token_ids, logprobs, elapsed_ms)."""
    from vllm import SamplingParams

    params = SamplingParams(temperature=0.0, max_tokens=16, logprobs=1)
    t0 = time.perf_counter()
    outputs = llm.generate([prompt], params, use_tqdm=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    comp = outputs[0].outputs[0]
    token_ids = list(comp.token_ids)
    logprobs = [lp[tid].logprob for tid, lp in zip(token_ids, comp.logprobs, strict=True)]
    return token_ids, logprobs, elapsed_ms


def _time_call(fn: Any) -> float:
    """Run fn() and return elapsed milliseconds."""
    t0 = time.perf_counter()
    fn()
    return round((time.perf_counter() - t0) * 1000.0, 2)


def run_sleep_smoke(
    model_name: str = "Qwen/Qwen3-0.6B",
    out_path: str | Path = "results/stage0_sleep_smoke.json",
) -> dict[str, Any]:
    """Boot vLLM 0.34.0 with enable_sleep_mode=True and probe L1 & L2 sleep/wake."""
    from vllm import LLM

    prompt = "2 + 2 equals"
    vram_before = _vram_used_mib()
    t0 = time.perf_counter()
    llm = LLM(
        model=model_name, enable_sleep_mode=True, dtype="bfloat16",
        gpu_memory_utilization=0.50, max_model_len=1024, enforce_eager=False,
    )
    boot_s = round(time.perf_counter() - t0, 3)
    vram_loaded = _vram_used_mib()
    toks_init, lps_init, gen_ms = _sample_once(llm, prompt)
    report = {
        "model": model_name, "command": " ".join(sys.argv), "env": capture_env_info(),
        "boot_s": boot_s, "vram_before_mib": vram_before, "vram_loaded_mib": vram_loaded,
        "initial_gen_ms": round(gen_ms, 2), "initial_tokens": toks_init,
        "initial_logprobs_sample": [round(x, 4) for x in lps_init[:4]],
        "sleep_level_1": _probe_sleep_level(llm, level=1, prompt=prompt, ref_toks=toks_init),
        "sleep_level_2": _probe_sleep_level(llm, level=2, prompt=prompt, ref_toks=None),
    }
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2))
    return report


def _probe_sleep_level(
    llm: Any, level: int, prompt: str, ref_toks: list[int] | None
) -> dict[str, Any]:
    """Measure sleep VRAM drop, granular wake_up(tags=...), and post-wake run."""
    sleep_ms = _time_call(lambda: llm.sleep(level=level))
    vram_asleep = _vram_used_mib()
    wake_w_ms = _time_call(lambda: llm.wake_up(tags=["weights"]))
    vram_weights = _vram_used_mib()
    wake_kv_ms = _time_call(lambda: llm.wake_up(tags=["kv_cache"]))
    vram_awake = _vram_used_mib()
    toks, _, gen_ms = _sample_once(llm, prompt)
    return {
        "sleep_ms": sleep_ms, "vram_asleep_mib": vram_asleep,
        "wake_weights_ms": wake_w_ms, "vram_after_weights_mib": vram_weights,
        "wake_kv_ms": wake_kv_ms, "vram_awake_mib": vram_awake,
        "post_wake_gen_ms": round(gen_ms, 2),
        "exact_token_match": (toks == ref_toks) if ref_toks is not None else None,
    }


def main() -> None:
    """CLI entrypoint for Stage 0 sleep/wake smoke check."""
    report = run_sleep_smoke()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
