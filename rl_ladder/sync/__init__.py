"""Weight synchronization primitives (disk, CUDA-IPC, LoRA, XOR+zstd, NCCL)."""

from rl_ladder.sync.disk import sync_via_disk
from rl_ladder.sync.ipc import IPCWeightSyncer
from rl_ladder.sync.lora_sync import LoRAWeightSyncer
from rl_ladder.sync.nccl_sync import DisaggregatedNCCLSyncer
from rl_ladder.sync.weights import SyncMetrics, iter_hf_weights, save_hf_weights_dir
from rl_ladder.sync.xor_delta import (
    DeltaPacket,
    TensorMeta,
    apply_xor_delta,
    deserialize_delta_packet,
    pack_xor_delta,
    serialize_delta_packet,
)

__all__ = [
    "DeltaPacket",
    "DisaggregatedNCCLSyncer",
    "IPCWeightSyncer",
    "LoRAWeightSyncer",
    "SyncMetrics",
    "TensorMeta",
    "apply_xor_delta",
    "deserialize_delta_packet",
    "iter_hf_weights",
    "pack_xor_delta",
    "save_hf_weights_dir",
    "serialize_delta_packet",
    "sync_via_disk",
]
