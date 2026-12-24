"""Unit tests for bit-exact XOR + zstd weight delta sync."""

import torch

from rl_ladder.sync.xor_delta import (
    apply_xor_delta,
    deserialize_delta_packet,
    pack_xor_delta,
    serialize_delta_packet,
)


def test_xor_delta_bit_exact_across_dtypes() -> None:
    torch.manual_seed(0)
    prev = {
        "w_bf16": torch.randn(64, 64, dtype=torch.bfloat16),
        "w_fp16": torch.randn(32, 32, dtype=torch.float16),
        "w_fp32": torch.randn(16, 16, dtype=torch.float32),
        "w_fp8": torch.randn(32, 32).to(torch.float8_e4m3fn),
    }
    nxt = {
        "w_bf16": (prev["w_bf16"] + 1e-4).to(torch.bfloat16),
        "w_fp16": (prev["w_fp16"] - 1e-3).to(torch.float16),
        "w_fp32": prev["w_fp32"] + 1e-5,
        "w_fp8": (prev["w_fp8"].float() + 0.05).to(torch.float8_e4m3fn),
    }
    packet = pack_xor_delta(prev, nxt)
    restored = deserialize_delta_packet(serialize_delta_packet(packet))
    working = {k: v.clone() for k, v in prev.items()}
    apply_xor_delta(working, restored)
    for key in nxt:
        assert torch.equal(working[key].view(torch.uint8), nxt[key].view(torch.uint8))


def test_xor_delta_compresses_sparse_rl_bf16_update() -> None:
    torch.manual_seed(1)
    prev_w = torch.randn(512, 512, dtype=torch.bfloat16)
    next_w = prev_w.clone()
    # Mimic RL step where ~98.5% of BF16 elements stay bit-identical
    flat = next_w.view(-1)
    idx = torch.randperm(flat.numel())[: int(0.015 * flat.numel())]
    flat[idx] = (flat[idx].float() + 1e-2).to(torch.bfloat16)
    packet = pack_xor_delta({"layer.weight": prev_w}, {"layer.weight": next_w})
    assert packet.identical_byte_frac > 0.98
    assert packet.compression_ratio < 0.08
    patched = {"layer.weight": prev_w.clone()}
    apply_xor_delta(patched, packet)
    assert torch.equal(patched["layer.weight"].view(torch.uint8), next_w.view(torch.uint8))
