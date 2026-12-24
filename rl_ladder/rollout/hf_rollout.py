"""R0 naive synchronous rollout backend using KV-cached HF forward decoding."""

from __future__ import annotations

import time
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase

from rl_ladder.rollout.types import RolloutBatch, Trajectory


def format_chat_prompt(tokenizer: PreTrainedTokenizerBase, user_prompt: str) -> str:
    """Apply chat template (thinking disabled for concise 256-tok RLVR) if present."""
    if not getattr(tokenizer, "chat_template", None):
        return user_prompt
    messages = [{"role": "user", "content": user_prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


class HFRolloutEngine:
    """Naive synchronous rollout generator backed directly by HF PyTorch decode."""

    def __init__(self, model: nn.Module, tokenizer: PreTrainedTokenizerBase) -> None:
        self.model = model
        self.tokenizer = tokenizer
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    @torch.no_grad()
    def generate(
        self,
        prompts: Sequence[str],
        max_new_tokens: int,
        temperature: float = 1.0,
        exact_lengths: Sequence[int] | None = None,
        version: int = 0,
    ) -> RolloutBatch:
        """Generate one synchronous batch and stream exact log pi_roll (O(B*V) RAM)."""
        input_ids, attn_mask = self._tokenize_left_padded(prompts)
        was_training = self.model.training
        prev_cache = getattr(self.model.config, "use_cache", True)
        self.model.eval()
        self.model.config.use_cache = True
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen_ids, gen_lps = self._decode_loop(input_ids, attn_mask, max_new_tokens, temperature, exact_lengths)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        self.model.config.use_cache = prev_cache
        if was_training:
            self.model.train()
        return self._pack_batch(input_ids, attn_mask, gen_ids, gen_lps, exact_lengths, version, wall_s)

    def _tokenize_left_padded(self, prompts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Left-pad prompts onto the model's device."""
        prev_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        enc = self.tokenizer(list(prompts), return_tensors="pt", padding=True)
        self.tokenizer.padding_side = prev_side
        device = next(self.model.parameters()).device
        return enc["input_ids"].to(device), enc["attention_mask"].to(device)

    def _decode_loop(
        self, input_ids: torch.Tensor, attn_mask: torch.Tensor,
        max_new_tokens: int, temperature: float, exact_lengths: Sequence[int] | None,
    ) -> tuple[list[list[int]], list[list[float]]]:
        """Step-by-step HF KV-cached decode capturing log pi_roll in O(B*V) RAM."""
        bsz = input_ids.shape[0]
        gen_max = max(exact_lengths) if exact_lengths is not None else max_new_tokens
        out = self.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True)
        past, logits = out.past_key_values, out.logits[:, -1, :]
        ids_cols: list[list[int]] = [[] for _ in range(bsz)]
        lp_cols: list[list[float]] = [[] for _ in range(bsz)]
        finished = torch.zeros(bsz, dtype=torch.bool, device=input_ids.device)
        eos_id = self.tokenizer.eos_token_id
        ones = torch.ones((bsz, 1), dtype=attn_mask.dtype, device=attn_mask.device)
        for step in range(gen_max):
            tok, lp = _sample_with_logprob(logits, temperature)
            _append_step(ids_cols, lp_cols, tok, lp)
            if exact_lengths is None and eos_id is not None:
                finished |= tok == eos_id
                if finished.all():
                    break
            if step + 1 == gen_max:
                break
            attn_mask = torch.cat([attn_mask, ones], dim=1)
            out = self.model(input_ids=tok.unsqueeze(-1), attention_mask=attn_mask, past_key_values=past, use_cache=True)
            past, logits = out.past_key_values, out.logits[:, -1, :]
        return ids_cols, lp_cols

    def _pack_batch(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        gen_ids: list[list[int]],
        gen_lps: list[list[float]],
        exact_lengths: Sequence[int] | None,
        version: int,
        wall_s: float,
    ) -> RolloutBatch:
        """Trim completions at exact_lengths or first EOS and build RolloutBatch."""
        eos_id = self.tokenizer.eos_token_id
        trajs: list[Trajectory] = []
        total_toks = 0
        for row in range(input_ids.shape[0]):
            p_ids = input_ids[row][attn_mask[row].bool()].cpu().tolist()
            cap = exact_lengths[row] if exact_lengths is not None else None
            r_ids, r_lps = _trim_response(gen_ids[row], gen_lps[row], eos_id, cap)
            text = self.tokenizer.decode(r_ids, skip_special_tokens=True)
            trajs.append(Trajectory(p_ids, r_ids, r_lps, text, version=version))
            total_toks += len(r_ids)
        return RolloutBatch(trajectories=trajs, wall_s=wall_s, total_generated_tokens=total_toks)


def _sample_with_logprob(logits: torch.Tensor, temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample one token per row and return exact log_softmax(logits / T)[tok]."""
    scaled = logits.float() if temperature <= 0.0 else logits.float() / temperature
    log_probs = F.log_softmax(scaled, dim=-1)
    if temperature <= 0.0:
        tok = log_probs.argmax(dim=-1)
    else:
        tok = torch.multinomial(log_probs.exp(), num_samples=1).squeeze(-1)
    lp = log_probs.gather(-1, tok.unsqueeze(-1)).squeeze(-1)
    return tok, lp


def _append_step(
    ids_cols: list[list[int]],
    lp_cols: list[list[float]],
    tok: torch.Tensor,
    lp: torch.Tensor,
) -> None:
    """Append one decode step's sampled tokens and log-probs to CPU lists."""
    for row, (t_id, t_lp) in enumerate(zip(tok.cpu().tolist(), lp.cpu().tolist(), strict=True)):
        ids_cols[row].append(t_id)
        lp_cols[row].append(t_lp)


def _trim_response(
    r_ids: list[int],
    r_lps: list[float],
    eos_id: int | None,
    exact_cap: int | None,
) -> tuple[list[int], list[float]]:
    """Trim response at exact_cap (synthetic) or first EOS token (RLVR)."""
    if exact_cap is not None:
        return r_ids[:exact_cap], r_lps[:exact_cap]
    if eos_id is not None and eos_id in r_ids:
        end = r_ids.index(eos_id) + 1
        return r_ids[:end], r_lps[:end]
    return r_ids, r_lps
