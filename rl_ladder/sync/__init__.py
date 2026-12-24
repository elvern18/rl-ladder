"""Weight synchronization primitives (XOR+zstd delta, disk, IPC, LoRA, NCCL)."""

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
    "TensorMeta",
    "apply_xor_delta",
    "deserialize_delta_packet",
    "pack_xor_delta",
    "serialize_delta_packet",
]
