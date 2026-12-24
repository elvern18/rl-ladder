"""R1/R3 baseline weight sync: save HF safetensors to disk + vLLM reload_weights."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch.nn as nn

from rl_ladder.sync.weights import SyncMetrics, save_hf_weights_dir


def sync_via_disk(
    model: nn.Module,
    vllm_engine: Any,
    ckpt_dir: str | Path,
) -> SyncMetrics:
    """Write merged HF safetensors to disk and call vLLM Worker.reload_weights."""
    t0 = time.perf_counter()
    t_save0 = time.perf_counter()
    dest, nbytes = save_hf_weights_dir(model, ckpt_dir)
    save_ms = (time.perf_counter() - t_save0) * 1000.0
    t_load0 = time.perf_counter()
    vllm_engine.llm.collective_rpc("reload_weights", kwargs={"weights_path": str(dest)})
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    wall_s = time.perf_counter() - t0
    return SyncMetrics(
        method="disk",
        wall_s=wall_s,
        payload_bytes=nbytes,
        details={"save_ms": round(save_ms, 2), "reload_ms": round(load_ms, 2)},
    )
