"""1D sequence packing, O(S)-memory causal SDPA, and chunked FP32 log-probs.

Avoids the transformers 5.x trap where passing attention_mask=None on packed
sequences triggers create_causal_mask to materialize an O(S^2) [1, 1, S, S]
mask. Registers a custom attention+mask pair that slices Q/K/V per sequence.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

PACKED_SDPA_NAME = "rl_ladder_packed_sdpa"


@dataclass(frozen=True)
class PackedBatch:
    """1D unpadded batch of variable-length trajectories with boundary metadata."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    target_ids: torch.Tensor
    response_mask: torch.Tensor
    seq_ids: torch.Tensor
    cu_seqlens: tuple[int, ...]
    seq_lens: tuple[int, ...]
    prompt_lens: tuple[int, ...]

    def to(self, device: torch.device | str) -> PackedBatch:
        """Move all tensor fields to device while keeping CPU boundary tuples."""
        return PackedBatch(
            input_ids=self.input_ids.to(device),
            position_ids=self.position_ids.to(device),
            target_ids=self.target_ids.to(device),
            response_mask=self.response_mask.to(device),
            seq_ids=self.seq_ids.to(device),
            cu_seqlens=self.cu_seqlens,
            seq_lens=self.seq_lens,
            prompt_lens=self.prompt_lens,
        )


def pack_sequences(
    sequences: Sequence[Sequence[int]],
    prompt_lens: Sequence[int],
) -> PackedBatch:
    """Pack variable-length token sequences into 1D tensors with zero padding."""
    if len(sequences) != len(prompt_lens) or not sequences:
        raise ValueError("sequences and prompt_lens must be non-empty and equal length")
    ids, pos, targets, resp_mask, seq_ids, lens = [], [], [], [], [], []
    cu = [0]
    for idx, (seq, p_len) in enumerate(zip(sequences, prompt_lens, strict=True)):
        n = len(seq)
        if n < 2:
            raise ValueError(f"Sequence {idx} length {n} must be >= 2")
        ids.extend(seq)
        pos.extend(range(n))
        targets.extend([*seq[1:], 0])
        resp_mask.extend(_build_response_mask(n, p_len))
        seq_ids.extend([idx] * n)
        lens.append(n)
        cu.append(cu[-1] + n)
    return _to_packed_batch(ids, pos, targets, resp_mask, seq_ids, cu, lens, prompt_lens)


def _to_packed_batch(
    ids: list[int],
    pos: list[int],
    targets: list[int],
    resp_mask: list[bool],
    seq_ids: list[int],
    cu: list[int],
    lens: list[int],
    prompt_lens: Sequence[int],
) -> PackedBatch:
    """Convert raw packed lists into a PackedBatch of tensors."""
    return PackedBatch(
        input_ids=torch.tensor([ids], dtype=torch.long),
        position_ids=torch.tensor([pos], dtype=torch.long),
        target_ids=torch.tensor(targets, dtype=torch.long),
        response_mask=torch.tensor(resp_mask, dtype=torch.bool),
        seq_ids=torch.tensor(seq_ids, dtype=torch.long),
        cu_seqlens=tuple(cu),
        seq_lens=tuple(lens),
        prompt_lens=tuple(prompt_lens),
    )


def _build_response_mask(seq_len: int, prompt_len: int) -> list[bool]:
    """Mark positions predicting response tokens (prompt_len-1 .. seq_len-2)."""
    start = max(prompt_len - 1, 0)
    end = seq_len - 1
    return [start <= i < end for i in range(seq_len)]


def _no_op_mask(**_kwargs: Any) -> None:
    """Return None in O(1) so transformers never allocates an O(S^2) 4D mask."""
    return None


def packed_sdpa_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float | None = None,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Per-sequence causal SDPA with zero cross-sequence leakage and O(S) RAM."""
    del module
    cu_seqlens = kwargs.get("cu_seqlens")
    gqa = query.shape[1] != key.shape[1]
    if cu_seqlens is None:
        is_causal = attention_mask is None and query.shape[2] > 1
        out = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask,
            dropout_p=dropout, is_causal=is_causal, scale=scaling, enable_gqa=gqa,
        )
        return out.transpose(1, 2).contiguous(), None
    offsets = cu_seqlens.tolist() if isinstance(cu_seqlens, torch.Tensor) else cu_seqlens
    out = _slice_causal_sdpa(query, key, value, offsets, dropout, scaling, gqa)
    return out.transpose(1, 2).contiguous(), None


def _slice_causal_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    offsets: Sequence[int],
    dropout: float,
    scaling: float | None,
    gqa: bool,
) -> torch.Tensor:
    """Run fused causal SDPA independently on each packed [start:end] slice."""
    out = torch.empty_like(query)
    for start, end in zip(offsets[:-1], offsets[1:], strict=True):
        out[:, :, start:end, :] = F.scaled_dot_product_attention(
            query[:, :, start:end, :],
            key[:, :, start:end, :],
            value[:, :, start:end, :],
            dropout_p=dropout,
            is_causal=True,
            scale=scaling,
            enable_gqa=gqa,
        )
    return out


def register_packed_sdpa() -> str:
    """Idempotently register rl_ladder_packed_sdpa in transformers registries."""
    if PACKED_SDPA_NAME not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(PACKED_SDPA_NAME, packed_sdpa_attention_forward)
    if PACKED_SDPA_NAME not in ALL_MASK_ATTENTION_FUNCTIONS:
        ALL_MASK_ATTENTION_FUNCTIONS.register(PACKED_SDPA_NAME, _no_op_mask)
    return PACKED_SDPA_NAME


@contextmanager
def use_packed_sdpa(model: nn.Module) -> Iterator[None]:
    """Temporarily switch a HF model's _attn_implementation to packed SDPA."""
    register_packed_sdpa()
    prev = getattr(model.config, "_attn_implementation", "sdpa")
    model.config._attn_implementation = PACKED_SDPA_NAME
    try:
        yield
    finally:
        model.config._attn_implementation = prev


def chunked_logprobs(
    hidden_states: torch.Tensor,
    lm_head: nn.Linear,
    target_ids: torch.Tensor,
    chunk_size: int = 256,
    fp32_lm_head: bool = True,
) -> torch.Tensor:
    """Compute per-token target log-probs in token chunks to cap logits VRAM.

    For Qwen3 (V=151,936), chunk_size=256 caps FP32 logits at ~155.6 MB instead
    of materializing multi-GB [S, V] tensors.
    """
    orig_shape = target_ids.shape
    flat_h = hidden_states.reshape(-1, hidden_states.shape[-1])
    flat_t = target_ids.reshape(-1)
    n_tokens = flat_h.shape[0]
    if n_tokens == 0:
        return torch.empty(orig_shape, device=flat_h.device, dtype=torch.float32)
    step = n_tokens if chunk_size <= 0 else chunk_size
    weight = lm_head.weight.float() if fp32_lm_head else lm_head.weight
    bias = None if lm_head.bias is None else (lm_head.bias.float() if fp32_lm_head else lm_head.bias)
    parts: list[torch.Tensor] = []
    for start in range(0, n_tokens, step):
        end = min(start + step, n_tokens)
        parts.append(_chunk_target_logprob(flat_h[start:end], flat_t[start:end], weight, bias, fp32_lm_head))
    return torch.cat(parts, dim=0).reshape(orig_shape)


def _chunk_target_logprob(
    h_chunk: torch.Tensor,
    t_chunk: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    fp32_lm_head: bool,
) -> torch.Tensor:
    """Project one token chunk through LM head and gather target log-probs."""
    h_in = h_chunk.float() if fp32_lm_head else h_chunk
    logits = F.linear(h_in, weight, bias).float()
    log_probs = F.log_softmax(logits, dim=-1)
    return log_probs.gather(-1, t_chunk.unsqueeze(-1)).squeeze(-1)
