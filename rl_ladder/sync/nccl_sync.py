"""R6 disaggregated multi-GPU weight sync over HTTP + NCCL (vLLM 0.34.0)."""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn as nn

from rl_ladder.sync.weights import SyncMetrics, iter_hf_weights


class DisaggregatedNCCLSyncer:
    """Pushes trainer weights to remote vLLM rollout servers via NCCL weight_transfer."""

    def __init__(
        self,
        rollout_urls: list[str],
        master_address: str = "127.0.0.1",
        master_port: int = 29550,
        world_size: int | None = None,
    ) -> None:
        self.rollout_urls = list(rollout_urls)
        self.master_address = master_address
        self.master_port = master_port
        self.world_size = world_size or (1 + len(rollout_urls))
        self.initialized = False
        self._engine: Any = None

    def init_group(self, model: nn.Module) -> None:
        """Initialize vLLM NCCL weight-transfer group across trainer + rollout GPUs."""
        from vllm.distributed.weight_transfer.clients import HTTPVLLMWeightSyncClient
        from vllm.distributed.weight_transfer.nccl_engine import (
            NCCLTrainerInitInfo,
            NCCLTrainerWeightTransferEngine,
        )

        from rl_ladder.sync.ipc import _MergedHFWeightSource

        clients = [HTTPVLLMWeightSyncClient(url) for url in self.rollout_urls]
        source = _MergedHFWeightSource(model)
        init_info = NCCLTrainerInitInfo(
            master_address=self.master_address,
            master_port=self.master_port,
            world_size=self.world_size,
            rank=0,
        )
        self._engine = NCCLTrainerWeightTransferEngine.trainer_init(
            init_info, client=clients[0], source=source
        )
        self.initialized = True

    def sync(self, model: nn.Module, version: int) -> SyncMetrics:
        """Broadcast weights to rollout GPUs (dry-run compatible if uninitialized)."""
        t0 = time.perf_counter()
        nbytes = sum(t.numel() * t.element_size() for _, t in iter_hf_weights(model))
        if self.initialized and self._engine is not None:
            torch.cuda.synchronize()
            self._engine.send_weights()
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        return SyncMetrics(
            method="nccl",
            wall_s=wall_s,
            payload_bytes=nbytes,
            details={"version": version, "targets": len(self.rollout_urls), "live": self.initialized},
        )
