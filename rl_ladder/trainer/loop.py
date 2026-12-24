"""Pure-PyTorch modular RL trainer driving R0-R6 from RLConfig flags."""

from __future__ import annotations

import gc
import time
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from rl_ladder.config import RLConfig
from rl_ladder.model.lora import count_trainable_params, inject_lora
from rl_ladder.rollout.types import Trajectory
from rl_ladder.trainer.losses import LossOutput, compute_group_advantages, compute_rl_loss
from rl_ladder.trainer.packing import chunked_logprobs, pack_sequences, use_packed_sdpa


@dataclass(frozen=True)
class TrainStepResult:
    """Telemetry returned by one pure-PyTorch RL optimizer step."""

    loss: float
    mean_abs_logp_diff: float
    max_rho: float
    p99_rho: float
    mean_rho: float
    k3_kl: float
    clip_frac: float
    active_tokens: int
    grad_norm: float
    peak_vram_mib: float
    pad_waste_frac: float
    step_s: float


class RLTrainer:
    """Single pure-PyTorch trainer supporting LoRA/FullFT and padded/packed forward."""

    def __init__(
        self,
        cfg: RLConfig,
        model: nn.Module | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        device: str | torch.device | None = None,
        grad_checkpointing: bool = True,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = torch.float16 if cfg.train_dtype == "fp16" else torch.bfloat16
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(cfg.model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.model = model or self._load_model(grad_checkpointing)
        self.lora_modules: list[str] = []
        if cfg.lora_enabled:
            self.lora_modules = inject_lora(self.model, cfg.lora_rank, cfg.lora_alpha, cfg.lora_targets)
        self.model.to(self.device)
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(params, lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.0)
        self.trainable_params, self.total_params = count_trainable_params(self.model)

    def _load_model(self, grad_checkpointing: bool) -> nn.Module:
        """Load HF causal LM in configured train_dtype with optional grad checkpointing."""
        model = AutoModelForCausalLM.from_pretrained(
            self.cfg.model_name, dtype=self.dtype, attn_implementation="sdpa"
        )
        model.config.use_cache = False
        if grad_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return model

    def train_step(
        self,
        trajectories: Sequence[Trajectory],
        rewards: Sequence[float],
        micro_batch_size: int | None = None,
    ) -> TrainStepResult:
        """Run one forward + backward + AdamW step using padded or packed path."""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        advs = compute_group_advantages(torch.tensor(rewards, dtype=torch.float32), self.cfg.group_size)
        if self.cfg.pack_sequences:
            out, pad_waste = self._backward_packed(trajectories, advs)
        else:
            out, pad_waste = self._backward_padded(trajectories, advs, micro_batch_size)
        params = [p for p in self.model.parameters() if p.requires_grad]
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, self.cfg.grad_clip).item())
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_mib = torch.cuda.max_memory_allocated(self.device) / (1024**2)
        else:
            peak_mib = 0.0
        return _pack_step_result(out, grad_norm, peak_mib, pad_waste, time.perf_counter() - t0)

    def _backward_packed(
        self, trajectories: Sequence[Trajectory], advs: torch.Tensor
    ) -> tuple[LossOutput, float]:
        """Zero-padding 1D packed forward with token-budgeted micro-batches."""
        chunks = _split_by_token_budget(trajectories, advs, max_tokens=2560)
        total_active = max(sum(t.response_len for t in trajectories), 1)
        outputs = [self._packed_microbatch(sub_t, sub_a, total_active) for sub_t, sub_a in chunks]
        return _merge_loss_outputs(outputs), 0.0

    def _packed_microbatch(
        self, trajectories: Sequence[Trajectory], advs: torch.Tensor, total_active: int
    ) -> LossOutput:
        """Run one packed 1D micro-batch + chunked FP32 log-prob backward."""
        batch = pack_sequences([t.full_ids for t in trajectories], [t.prompt_len for t in trajectories]).to(self.device)
        roll_lps = _flatten_rollout_logprobs(trajectories, self.device)
        tok_advs = _flatten_token_advantages(trajectories, advs, self.device)
        with use_packed_sdpa(self.model):
            hidden = self.model.model(
                input_ids=batch.input_ids, position_ids=batch.position_ids,
                cu_seqlens=batch.cu_seqlens, use_cache=False,
            ).last_hidden_state.squeeze(0)
            active = batch.response_mask
            logp_tr = chunked_logprobs(
                hidden[active], self.model.lm_head, batch.target_ids[active],
                chunk_size=self.cfg.chunked_logprob_size, fp32_lm_head=self.cfg.fp32_lm_head,
            )
            out = compute_rl_loss(
                logp_tr, roll_lps, tok_advs, torch.ones_like(logp_tr, dtype=torch.bool),
                mode=self.cfg.loss_mode, clip_low=self.cfg.clip_low, clip_high=self.cfg.clip_high,
                tis_cap=self.cfg.tis_cap, seq_ids=batch.seq_ids[active],
            )
            if out.active_tokens > 0:
                (out.loss * (out.active_tokens / total_active)).backward()
        return out

    def _backward_padded(
        self,
        trajectories: Sequence[Trajectory],
        advs: torch.Tensor,
        micro_batch_size: int | None,
    ) -> tuple[LossOutput, float]:
        """Naive padded 2D forward with micro-batch accumulation to fit 12 GB VRAM."""
        global_max = max(len(t.full_ids) for t in trajectories)
        real_toks = sum(len(t.full_ids) for t in trajectories)
        pad_waste = 1.0 - real_toks / (global_max * len(trajectories))
        mb = micro_batch_size or (1 if global_max >= 1024 else 4)
        total_active = max(sum(t.response_len for t in trajectories), 1)
        outputs: list[LossOutput] = []
        for start in range(0, len(trajectories), mb):
            sub_t = trajectories[start : start + mb]
            sub_a = advs[start : start + mb]
            out = self._padded_microbatch(sub_t, sub_a, global_max, total_active)
            outputs.append(out)
        return _merge_loss_outputs(outputs), pad_waste

    def _padded_microbatch(
        self,
        trajs: Sequence[Trajectory],
        advs: torch.Tensor,
        pad_to: int,
        total_active: int,
    ) -> LossOutput:
        """Run one padded micro-batch and accumulate scaled gradients."""
        ids, attn, targets, roll_lp, resp_mask, tok_adv = _build_padded_tensors(
            trajs, advs, pad_to, self.tokenizer.pad_token_id, self.device
        )
        hidden = self.model.model(
            input_ids=ids, attention_mask=attn, use_cache=False
        ).last_hidden_state[:, :-1, :]
        if self.cfg.chunked_logprob_size > 0:
            logp_tr = chunked_logprobs(
                hidden, self.model.lm_head, targets,
                chunk_size=self.cfg.chunked_logprob_size, fp32_lm_head=self.cfg.fp32_lm_head,
            )
        else:
            logits = self.model.lm_head(hidden.float() if self.cfg.fp32_lm_head else hidden).float()
            logp_tr = F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        out = compute_rl_loss(
            logp_tr, roll_lp, tok_adv, resp_mask, mode=self.cfg.loss_mode,
            clip_low=self.cfg.clip_low, clip_high=self.cfg.clip_high, tis_cap=self.cfg.tis_cap,
        )
        if out.active_tokens > 0:
            (out.loss * (out.active_tokens / total_active)).backward()
        return out

    def offload_to_cpu(self) -> None:
        """Move model and AdamW states to CPU so colocated vLLM can wake up."""
        self.model.to("cpu")
        for state in self.optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to("cpu")
        if self.device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

    def reload_to_gpu(self) -> None:
        """Move model and AdamW states back to GPU after vLLM sleeps."""
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(1.0)
        self.model.to(self.device)
        for state in self.optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(self.device)


def _split_by_token_budget(
    trajectories: Sequence[Trajectory], advs: torch.Tensor, max_tokens: int
) -> list[tuple[list[Trajectory], torch.Tensor]]:
    """Greedily pack trajectories into micro-batches bounded by max_tokens."""
    groups: list[tuple[list[Trajectory], list[int]]] = []
    cur_t: list[Trajectory] = []
    cur_i: list[int] = []
    cur_toks = 0
    for idx, traj in enumerate(trajectories):
        n = len(traj.full_ids)
        if cur_t and cur_toks + n > max_tokens:
            groups.append((cur_t, cur_i))
            cur_t, cur_i, cur_toks = [], [], 0
        cur_t.append(traj)
        cur_i.append(idx)
        cur_toks += n
    if cur_t:
        groups.append((cur_t, cur_i))
    return [(ts, advs[idxs]) for ts, idxs in groups]


def _flatten_rollout_logprobs(trajs: Sequence[Trajectory], device: torch.device) -> torch.Tensor:
    """Concatenate response rollout log-probs in packed order."""
    vals = [lp for t in trajs for lp in t.response_logprobs]
    return torch.tensor(vals, dtype=torch.float32, device=device)


def _flatten_token_advantages(
    trajs: Sequence[Trajectory], advs: torch.Tensor, device: torch.device
) -> torch.Tensor:
    """Expand per-trajectory advantages to match packed response tokens."""
    vals = [float(advs[i].item()) for i, t in enumerate(trajs) for _ in range(t.response_len)]
    return torch.tensor(vals, dtype=torch.float32, device=device)


def _build_padded_tensors(
    trajs: Sequence[Trajectory],
    advs: torch.Tensor,
    pad_to: int,
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    """Right-pad trajectories to global max length pad_to for R0/R1 baseline."""
    bsz = len(trajs)
    ids = torch.full((bsz, pad_to), pad_id, dtype=torch.long)
    attn = torch.zeros((bsz, pad_to), dtype=torch.long)
    roll_lp = torch.zeros((bsz, pad_to - 1), dtype=torch.float32)
    resp_mask = torch.zeros((bsz, pad_to - 1), dtype=torch.bool)
    tok_adv = torch.zeros((bsz, pad_to - 1), dtype=torch.float32)
    for row, traj in enumerate(trajs):
        full = traj.full_ids
        ids[row, : len(full)] = torch.tensor(full, dtype=torch.long)
        attn[row, : len(full)] = 1
        start = traj.prompt_len - 1
        end = start + traj.response_len
        roll_lp[row, start:end] = torch.tensor(traj.response_logprobs, dtype=torch.float32)
        resp_mask[row, start:end] = True
        tok_adv[row, start:end] = float(advs[row].item())
    targets = ids[:, 1:].contiguous()
    return tuple(t.to(device) for t in (ids, attn, targets, roll_lp, resp_mask, tok_adv))


def _merge_loss_outputs(outputs: Sequence[LossOutput]) -> LossOutput:
    """Token-weighted aggregation across micro-batches."""
    tot = sum(o.active_tokens for o in outputs)
    if tot == 0:
        return outputs[0]
    w = [o.active_tokens / tot for o in outputs]
    return LossOutput(
        loss=torch.tensor(sum(wi * o.loss.item() for wi, o in zip(w, outputs, strict=True))),
        mean_abs_logp_diff=sum(wi * o.mean_abs_logp_diff for wi, o in zip(w, outputs, strict=True)),
        max_rho=max(o.max_rho for o in outputs),
        p99_rho=max(o.p99_rho for o in outputs),
        mean_rho=sum(wi * o.mean_rho for wi, o in zip(w, outputs, strict=True)),
        k3_kl=sum(wi * o.k3_kl for wi, o in zip(w, outputs, strict=True)),
        clip_frac=sum(wi * o.clip_frac for wi, o in zip(w, outputs, strict=True)),
        active_tokens=tot,
    )


def _pack_step_result(
    out: LossOutput, grad_norm: float, peak_mib: float, pad_waste: float, step_s: float
) -> TrainStepResult:
    """Convert LossOutput + runtime metrics into immutable TrainStepResult."""
    return TrainStepResult(
        loss=round(float(out.loss.item()), 6),
        mean_abs_logp_diff=round(out.mean_abs_logp_diff, 6),
        max_rho=round(out.max_rho, 4),
        p99_rho=round(out.p99_rho, 4),
        mean_rho=round(out.mean_rho, 4),
        k3_kl=round(out.k3_kl, 6),
        clip_frac=round(out.clip_frac, 4),
        active_tokens=out.active_tokens,
        grad_norm=round(grad_norm, 4),
        peak_vram_mib=round(peak_mib, 1),
        pad_waste_frac=round(pad_waste, 4),
        step_s=round(step_s, 4),
    )
