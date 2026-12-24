"""R3+ LoRA-only delta sync: hot-swap tiny 33.25 MiB adapters into vLLM."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch.nn as nn

from rl_ladder.config import RLConfig
from rl_ladder.model.lora import export_lora_adapter
from rl_ladder.sync.weights import SyncMetrics


class LoRAWeightSyncer:
    """Exports only trainable LoRA A/B safetensors and hot-swaps vLLM LoRARequest."""

    def __init__(self, cfg: RLConfig, base_dir: str | Path) -> None:
        self.cfg = cfg
        self.base_dir = Path(base_dir)
        self.version = 0

    def sync(self, model: nn.Module, vllm_engine: Any) -> SyncMetrics:
        """Write adapter (~33 MiB for Qwen3-1.7B r=16) and bind new LoRARequest."""
        from vllm.lora.request import LoRARequest

        self.version += 1
        out_dir = self.base_dir / f"step_{self.version:04d}"
        t0 = time.perf_counter()
        export_lora_adapter(
            model, out_dir, self.cfg.lora_rank, self.cfg.lora_alpha, self.cfg.lora_targets
        )
        req = LoRARequest(f"rl_step_{self.version}", self.version, str(out_dir))
        vllm_engine.set_lora_request(req)
        wall_s = time.perf_counter() - t0
        nbytes = (out_dir / "adapter_model.safetensors").stat().st_size
        return SyncMetrics(
            method="lora",
            wall_s=wall_s,
            payload_bytes=nbytes,
            details={"adapter_version": self.version, "adapter_dir": str(out_dir)},
        )
