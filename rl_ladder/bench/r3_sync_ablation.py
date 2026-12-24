"""R3 4-way weight-sync ablation: Disk vs CUDA-IPC vs LoRA vs XOR+zstd delta."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

from rl_ladder.bench.profiler import capture_env_info
from rl_ladder.bench.runner import _save_json
from rl_ladder.config import RLConfig
from rl_ladder.rollout.hf_rollout import HFRolloutEngine, format_chat_prompt
from rl_ladder.rollout.vllm_rollout import VLLMRolloutEngine
from rl_ladder.sync.disk import sync_via_disk
from rl_ladder.sync.ipc import IPCWeightSyncer
from rl_ladder.sync.lora_sync import LoRAWeightSyncer
from rl_ladder.sync.weights import iter_hf_weights
from rl_ladder.sync.xor_delta import apply_xor_delta, pack_xor_delta
from rl_ladder.trainer.loop import RLTrainer


def measure_xor_fullft_qwen3_0p6b(lrs: tuple[float, ...] = (1e-6, 1e-5)) -> list[dict[str, Any]]:
    """Measure real Baseten XOR+zstd compression after 1 FullFT RL step on Qwen3-0.6B."""
    results: list[dict[str, Any]] = []
    for lr in lrs:
        cfg = RLConfig.for_rung(
            "R2", model_name="Qwen/Qwen3-0.6B", rollout_backend="hf",
            sleep_mode="none", sync_method="none", lora_enabled=False, lr=lr, group_size=2,
        )
        trainer = RLTrainer(cfg)
        prev = {k: v.detach().cpu().clone() for k, v in iter_hf_weights(trainer.model)}
        roll = HFRolloutEngine(trainer.model, trainer.tokenizer)
        prompts = [format_chat_prompt(trainer.tokenizer, "Compute (4 + 6) * 2.")] * 2
        batch = roll.generate(prompts, max_new_tokens=32, temperature=1.0, exact_lengths=[32, 32])
        trainer.train_step(batch.trajectories, rewards=[1.0, 0.0])
        nxt = {k: v.detach().cpu().clone() for k, v in iter_hf_weights(trainer.model)}
        results.append(_time_xor_roundtrip(prev, nxt, lr))
        del trainer, prev, nxt
        _clear_cuda()
    return results


def _time_xor_roundtrip(
    prev: dict[str, torch.Tensor], nxt: dict[str, torch.Tensor], lr: float
) -> dict[str, Any]:
    """Pack XOR+zstd delta, decompress & patch in-place, and verify bit-exact parity."""
    pkt = pack_xor_delta(prev, nxt, zstd_level=3)
    target = {k: v.clone() for k, v in prev.items()}
    t0 = time.perf_counter()
    apply_xor_delta(target, pkt)
    patch_ms = (time.perf_counter() - t0) * 1000.0
    bit_exact = all(
        torch.equal(target[k].view(torch.uint8), nxt[k].view(torch.uint8)) for k in nxt
    )
    return {
        "model": "Qwen/Qwen3-0.6B", "lr": lr,
        "raw_mib": round(pkt.raw_bytes / (1024**2), 2),
        "compressed_mib": round(pkt.compressed_bytes / (1024**2), 2),
        "compression_pct": round(pkt.compression_ratio * 100.0, 3),
        "identical_byte_pct": round(pkt.identical_byte_frac * 100.0, 3),
        "pack_ms": round(pkt.pack_ms, 2), "patch_ms": round(patch_ms, 2), "bit_exact": bit_exact,
    }


def measure_vllm_sync_arm(method: str, model_name: str = "Qwen/Qwen3-1.7B", trials: int = 3) -> dict[str, Any]:
    """Benchmark Disk, CUDA-IPC, or LoRA-only sync directly into vLLM 0.34.0."""
    tmp = Path(tempfile.mkdtemp(prefix=f"rl_r3_{method}_"))
    sleep_mode = "none" if method == "lora" else "level2"
    gpu_util = 0.45 if method == "lora" else 0.55
    cfg = RLConfig.for_rung(
        "R3", model_name=model_name, sync_method=method,
        sleep_mode=sleep_mode, gpu_memory_utilization=gpu_util,
    )
    vllm_eng = VLLMRolloutEngine(cfg, max_model_len=1024)
    if sleep_mode != "none":
        vllm_eng.sleep(level=2)
    trainer = RLTrainer(cfg)
    try:
        return _dispatch_sync_arm(method, cfg, trainer, vllm_eng, tmp, trials)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        del trainer, vllm_eng
        _clear_cuda()


def _dispatch_sync_arm(
    method: str, cfg: RLConfig, trainer: RLTrainer, vllm_eng: VLLMRolloutEngine, tmp: Path, trials: int
) -> dict[str, Any]:
    """Run timed trials for one sync method and format summary metrics."""
    if method == "ipc":
        times_ms, payload_mib, extra = _bench_ipc(trainer, vllm_eng, trials)
    elif method == "lora":
        times_ms, payload_mib, extra = _bench_lora(cfg, trainer, vllm_eng, tmp, trials)
    else:
        times_ms, payload_mib, extra = _bench_disk(trainer, vllm_eng, tmp, trials)
    med_ms = sorted(times_ms)[len(times_ms) // 2]
    return {
        "method": method, "model": cfg.model_name, "payload_mib": payload_mib,
        "trials_ms": times_ms, "median_ms": med_ms,
        "effective_gb_per_s": round((payload_mib / 1024.0) / max(med_ms / 1000.0, 1e-6), 2),
        "details": extra,
    }


def _bench_ipc(trainer: RLTrainer, vllm_eng: VLLMRolloutEngine, trials: int) -> tuple[list[float], float, dict[str, Any]]:
    """Measure GPU->GPU in-memory weight transfer (CUDA-IPC on Linux, direct GPU on WSL2)."""
    from rl_ladder.sync.ipc import sync_in_memory_gpu

    vllm_eng.wake_up(tags=["weights"])
    times, mib = [], 0.0
    for _ in range(trials):
        m = sync_in_memory_gpu(trainer.model, vllm_eng)
        times.append(round(m.wall_s * 1000.0, 2))
        mib = round(m.payload_mib, 2)
    return times, mib, {"backend": "in_memory_gpu_direct", "wsl2_cuIpcOpenMemHandle_err400": True}


def _bench_lora(
    cfg: RLConfig, trainer: RLTrainer, vllm_eng: VLLMRolloutEngine, tmp: Path, trials: int
) -> tuple[list[float], float, dict[str, Any]]:
    """Measure 33.25 MiB LoRA export + vLLM LoRARequest hot-swap."""
    syncer = LoRAWeightSyncer(cfg, tmp / "lora")
    times, load_times, mib = [], [], 0.0
    for _ in range(trials):
        m = syncer.sync(trainer.model, vllm_eng)
        t0 = time.perf_counter()
        vllm_eng.generate(["2+2="], max_new_tokens=4, temperature=0.0)
        load_ms = (time.perf_counter() - t0) * 1000.0
        times.append(round(m.wall_s * 1000.0, 2))
        load_times.append(round(load_ms, 2))
        mib = round(m.payload_mib, 2)
    return times, mib, {"first_gen_with_adapter_ms": load_times}


def _bench_disk(trainer: RLTrainer, vllm_eng: VLLMRolloutEngine, tmp: Path, trials: int) -> tuple[list[float], float, dict[str, Any]]:
    """Measure Disk safetensors write + vLLM reload_weights."""
    trainer.offload_to_cpu()
    vllm_eng.wake_up(tags=["weights"])
    times, mib, last = [], 0.0, {}
    for _ in range(trials):
        m = sync_via_disk(trainer.model, vllm_eng, tmp / "ckpt")
        times.append(round(m.wall_s * 1000.0, 2))
        mib = round(m.payload_mib, 2)
        last = m.details
    return times, mib, last


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    """CLI entrypoint supporting single-arm clean-process execution."""
    p = argparse.ArgumentParser(description="R3 4-way weight-sync ablation")
    p.add_argument("--arm", choices=["disk", "ipc", "lora", "xor"], required=True)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--out", default="results/r3_sync_ablation.json")
    args = p.parse_args()
    out = Path(args.out)
    report = json.loads(out.read_text()) if out.exists() else {
        "rung": "R3", "experiment": "4way_weight_sync_ablation",
        "command": " ".join(sys.argv), "env": capture_env_info(), "arms": {},
    }
    res = measure_xor_fullft_qwen3_0p6b() if args.arm == "xor" else measure_vllm_sync_arm(args.arm, trials=args.trials)
    report["arms"][args.arm] = res
    _save_json(report, out)
    print(args.arm.upper(), json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
