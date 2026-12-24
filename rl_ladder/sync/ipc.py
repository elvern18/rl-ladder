"""R3 CUDA-IPC weight sync using vLLM 0.34.0 native packed IPC weight transfer."""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import torch
import torch.nn as nn

from rl_ladder.sync.weights import SyncMetrics, iter_hf_weights


class _LocalLLMWeightSyncClient:
    """Adapter bridging an in-process vllm.LLM to VLLMWeightSyncClient protocol."""

    def __init__(self, llm: Any) -> None:
        self.llm = llm

    def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> None:
        from vllm.distributed.weight_transfer.base import WeightTransferInitRequest

        self.llm.init_weight_transfer_engine(WeightTransferInitRequest(init_info=init_info))

    def shutdown_weight_transfer_engine(self) -> None:
        self.llm.shutdown_weight_transfer_engine()

    def start_weight_update(self) -> None:
        self.llm.start_weight_update()

    def update_weights(self, update_info: dict[str, Any]) -> None:
        from vllm.distributed.weight_transfer.base import WeightTransferUpdateRequest

        self.llm.update_weights(WeightTransferUpdateRequest(update_info=update_info))

    def finish_weight_update(self, weight_version: str | None = None) -> None:
        self.llm.finish_weight_update(weight_version=weight_version)


class _MergedHFWeightSource:
    """WeightSource yielding merged HF-named GPU tensors for vLLM IPC/NCCL."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.metadata = self._build_metadata()

    def _build_metadata(self) -> dict[str, Any]:
        from vllm.distributed.weight_transfer.base import ParamMeta

        return {
            name: ParamMeta(name=name, dtype=t.dtype, shape=tuple(t.shape))
            for name, t in iter_hf_weights(self.model)
        }

    def implements_iter_full(self) -> bool:
        return True

    def owned_names(self, rank: int) -> list[str]:
        del rank
        return list(self.metadata.keys())

    def iter_full(self) -> Iterator[tuple[str, torch.Tensor]]:
        yield from iter_hf_weights(self.model)


class IPCWeightSyncer:
    """Zero-host-copy CUDA-IPC weight sync into a colocated vLLM 0.34.0 engine."""

    def __init__(
        self,
        model: nn.Module,
        vllm_engine: Any,
        packed_buffer_mib: int = 256,
    ) -> None:
        from vllm.distributed.weight_transfer.ipc_engine import (
            IPCTrainerInitInfo,
            IPCTrainerWeightTransferEngine,
        )

        self.source = _MergedHFWeightSource(model)
        self.client = _LocalLLMWeightSyncClient(vllm_engine.llm)
        init_info = IPCTrainerInitInfo(
            rank=0,
            packed=True,
            packed_buffer_size_bytes=packed_buffer_mib * 1024 * 1024,
        )
        self.engine = IPCTrainerWeightTransferEngine.trainer_init(
            init_info, client=self.client, source=self.source
        )
        self.payload_bytes = sum(
            m.shape.numel() if hasattr(m.shape, "numel") else _numel(m.shape) * m.dtype.itemsize
            for m in self.source.metadata.values()
        )

    def sync(self) -> SyncMetrics:
        """Stream merged GPU weights via packed CUDA IPC handles into vLLM."""
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.engine.send_weights()
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        return SyncMetrics(
            method="ipc",
            wall_s=wall_s,
            payload_bytes=self.payload_bytes,
            details={"packed": True},
        )


def sync_in_memory_gpu(model: nn.Module, vllm_engine: Any) -> SyncMetrics:
    """Direct GPU->GPU in-process weight sync via streaming reload_weights."""
    from rl_ladder.model.lora import merge_all, unmerge_all

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    merge_all(model)
    nbytes = 0

    def _stream() -> Iterator[tuple[str, torch.Tensor]]:
        nonlocal nbytes
        for name, tensor in iter_hf_weights(model):
            nbytes += tensor.numel() * tensor.element_size()
            yield name, tensor

    try:
        vllm_engine.llm.collective_rpc("reload_weights", kwargs={"weights_iterator": _stream()})
    finally:
        unmerge_all(model)
    torch.cuda.synchronize()
    return SyncMetrics(
        method="in_memory_gpu", wall_s=time.perf_counter() - t0,
        payload_bytes=nbytes, details={"zero_host_copy": True, "streaming_generator": True},
    )


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n
