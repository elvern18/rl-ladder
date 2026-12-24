"""Bit-exact XOR + zstd weight delta sync (Baseten RL Rollouts mechanism).

Between RL steps, tiny learning rates leave >98% of BF16 bytes identical.
XORing raw bytes turns unchanged bytes into long 0x00 runs that zstd crushes
to ~2% of raw payload size, while a ^ (a ^ b) == b restores exact bits.
"""

from __future__ import annotations

import json
import struct
import time
from dataclasses import dataclass

import numpy as np
import torch
import zstandard as zstd

_DTYPE_TO_STR = {
    torch.float32: "float32",
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float8_e4m3fn: "float8_e4m3fn",
    torch.int8: "int8",
    torch.uint8: "uint8",
}
_STR_TO_DTYPE = {v: k for k, v in _DTYPE_TO_STR.items()}


@dataclass(frozen=True)
class TensorMeta:
    """Metadata needed to unpack one tensor slice from a flat XOR buffer."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    nbytes: int


@dataclass(frozen=True)
class DeltaPacket:
    """Compressed bit-exact weight delta between step k and step k+1."""

    metas: tuple[TensorMeta, ...]
    compressed: bytes
    raw_bytes: int
    identical_byte_frac: float
    pack_ms: float

    @property
    def compressed_bytes(self) -> int:
        return len(self.compressed)

    @property
    def compression_ratio(self) -> float:
        return 0.0 if self.raw_bytes == 0 else self.compressed_bytes / self.raw_bytes


def _tensor_as_u8(tensor: torch.Tensor) -> np.ndarray:
    """View any CPU contiguous tensor as a flat uint8 numpy byte array."""
    cpu = tensor.detach().cpu().contiguous()
    raw = cpu.view(torch.uint8).numpy()
    return raw.reshape(-1)


def pack_xor_delta(
    prev_state: dict[str, torch.Tensor],
    next_state: dict[str, torch.Tensor],
    zstd_level: int = 3,
) -> DeltaPacket:
    """XOR raw tensor bytes between prev_state and next_state and zstd-compress."""
    t0 = time.perf_counter()
    metas: list[TensorMeta] = []
    xor_chunks: list[np.ndarray] = []
    zero_bytes = 0
    raw_bytes = 0
    for name in sorted(next_state):
        if name not in prev_state:
            raise KeyError(f"Key {name!r} missing from prev_state")
        prev_u8 = _tensor_as_u8(prev_state[name])
        next_u8 = _tensor_as_u8(next_state[name])
        if prev_u8.size != next_u8.size:
            raise ValueError(f"Byte-size mismatch on {name!r}: {prev_u8.size} vs {next_u8.size}")
        diff = np.bitwise_xor(prev_u8, next_u8)
        zero_bytes += int(diff.size - np.count_nonzero(diff))
        raw_bytes += diff.size
        xor_chunks.append(diff)
        metas.append(TensorMeta(name, tuple(next_state[name].shape), _DTYPE_TO_STR[next_state[name].dtype], diff.size))
    flat = np.concatenate(xor_chunks) if xor_chunks else np.empty(0, dtype=np.uint8)
    compressed = zstd.ZstdCompressor(level=zstd_level).compress(flat.tobytes())
    pack_ms = (time.perf_counter() - t0) * 1000.0
    frac = 1.0 if raw_bytes == 0 else zero_bytes / raw_bytes
    return DeltaPacket(tuple(metas), compressed, raw_bytes, frac, pack_ms)


@torch.no_grad()
def apply_xor_delta(
    base_state: dict[str, torch.Tensor],
    packet: DeltaPacket,
) -> dict[str, torch.Tensor]:
    """Decompress XOR payload and patch base_state bit-exactly in-place."""
    raw = zstd.ZstdDecompressor().decompress(packet.compressed)
    flat_diff = np.frombuffer(raw, dtype=np.uint8)
    offset = 0
    for meta in packet.metas:
        if meta.name not in base_state:
            raise KeyError(f"Key {meta.name!r} missing from base_state")
        target = base_state[meta.name]
        device = target.device
        base_u8 = _tensor_as_u8(target)
        patched_u8 = np.bitwise_xor(base_u8, flat_diff[offset : offset + meta.nbytes])
        offset += meta.nbytes
        dtype = _STR_TO_DTYPE[meta.dtype]
        rebuilt = torch.from_numpy(patched_u8.copy()).view(dtype).reshape(meta.shape)
        target.copy_(rebuilt.to(device))
    return base_state


def serialize_delta_packet(packet: DeltaPacket) -> bytes:
    """Serialize DeltaPacket into [4B header_len][JSON header][zstd payload]."""
    header = json.dumps(
        {
            "raw_bytes": packet.raw_bytes,
            "identical_byte_frac": packet.identical_byte_frac,
            "pack_ms": packet.pack_ms,
            "metas": [
                {"name": m.name, "shape": list(m.shape), "dtype": m.dtype, "nbytes": m.nbytes}
                for m in packet.metas
            ],
        }
    ).encode("utf-8")
    return struct.pack("<I", len(header)) + header + packet.compressed


def deserialize_delta_packet(blob: bytes) -> DeltaPacket:
    """Deserialize wire bytes back into a DeltaPacket."""
    header_len = struct.unpack("<I", blob[:4])[0]
    info = json.loads(blob[4 : 4 + header_len].decode("utf-8"))
    metas = tuple(
        TensorMeta(m["name"], tuple(m["shape"]), m["dtype"], m["nbytes"])
        for m in info["metas"]
    )
    return DeltaPacket(
        metas=metas,
        compressed=blob[4 + header_len :],
        raw_bytes=info["raw_bytes"],
        identical_byte_frac=info["identical_byte_frac"],
        pack_ms=info["pack_ms"],
    )
