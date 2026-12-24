"""RL policy losses (GRPO, TIS, CISPO, GSPO) and train-inference telemetry."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from rl_ladder.config import LossMode


@dataclass(frozen=True)
class LossOutput:
    """Differentiable loss scalar plus detached train-inference mismatch stats."""

    loss: torch.Tensor
    mean_abs_logp_diff: float
    max_rho: float
    p99_rho: float
    mean_rho: float
    k3_kl: float
    clip_frac: float
    active_tokens: int


def compute_group_advantages(
    rewards: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Normalize rewards within each prompt group of size G (GRPO)."""
    if rewards.numel() % group_size != 0:
        raise ValueError(f"rewards count {rewards.numel()} not divisible by G={group_size}")
    grouped = rewards.float().reshape(-1, group_size)
    mean = grouped.mean(dim=-1, keepdim=True)
    std = grouped.std(dim=-1, unbiased=False, keepdim=True)
    return ((grouped - mean) / (std + eps)).reshape(-1)


@torch.no_grad()
def compute_mismatch_telemetry(
    logp_train: torch.Tensor,
    logp_roll: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float]:
    """Measure per-token train-inference mismatch |log p_tr - log p_ro|, rho, k3 KL."""
    active = mask.bool()
    if not active.any():
        return {"mean_abs_logp_diff": 0.0, "max_rho": 1.0, "p99_rho": 1.0, "mean_rho": 1.0, "k3_kl": 0.0}
    diff = (logp_train[active] - logp_roll[active]).float()
    rho = diff.clamp(-20.0, 20.0).exp()
    rev = (-diff).clamp(-20.0, 20.0)
    k3_kl = (rev.exp() - rev - 1.0).mean().item()
    return {
        "mean_abs_logp_diff": diff.abs().mean().item(),
        "max_rho": rho.max().item(),
        "p99_rho": torch.quantile(rho, 0.99).item(),
        "mean_rho": rho.mean().item(),
        "k3_kl": k3_kl,
    }


def compute_rl_loss(
    logp_train: torch.Tensor,
    logp_roll: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    mode: LossMode = "grpo",
    clip_low: float = 0.2,
    clip_high: float = 0.2,
    tis_cap: float = 2.0,
    seq_ids: torch.Tensor | None = None,
) -> LossOutput:
    """Compute masked GRPO, TIS, CISPO, or GSPO loss with mismatch telemetry."""
    active = mask.bool()
    n_active = int(active.sum().item())
    if n_active == 0:
        zero = (logp_train * 0.0).sum()
        return LossOutput(zero, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0)
    stats = compute_mismatch_telemetry(logp_train, logp_roll, active)
    if mode == "gspo":
        loss, clip_frac = _gspo_loss(logp_train, logp_roll, advantages, active, clip_low, clip_high, seq_ids)
    elif mode == "grpo":
        loss, clip_frac = _grpo_loss(logp_train, logp_roll, advantages, active, clip_low, clip_high)
    elif mode == "tis":
        loss, clip_frac = _tis_loss(logp_train, logp_roll, advantages, active, tis_cap)
    elif mode == "cispo":
        loss, clip_frac = _cispo_loss(logp_train, logp_roll, advantages, active, clip_low, clip_high)
    else:
        raise ValueError(f"Unsupported loss mode: {mode!r}")
    return LossOutput(loss=loss, clip_frac=clip_frac, active_tokens=n_active, **stats)


def _grpo_loss(
    logp_train: torch.Tensor,
    logp_roll: torch.Tensor,
    advantages: torch.Tensor,
    active: torch.Tensor,
    clip_low: float,
    clip_high: float,
) -> tuple[torch.Tensor, float]:
    """Standard token-level PPO/GRPO clipped surrogate (zeroes grad outside clip)."""
    log_r = (logp_train[active] - logp_roll[active]).float().clamp(-20.0, 20.0)
    rho = log_r.exp()
    adv = advantages[active].float()
    clipped = torch.clamp(rho, 1.0 - clip_low, 1.0 + clip_high)
    surr1 = rho * adv
    surr2 = clipped * adv
    clip_frac = (surr2 < surr1).float().mean().item()
    return -torch.minimum(surr1, surr2).mean(), clip_frac


def _tis_loss(
    logp_train: torch.Tensor,
    logp_roll: torch.Tensor,
    advantages: torch.Tensor,
    active: torch.Tensor,
    tis_cap: float,
) -> tuple[torch.Tensor, float]:
    """Truncated Importance Sampling: stop_grad(min(rho, C)) * A * log pi."""
    lp_tr = logp_train[active].float()
    rho = (lp_tr.detach() - logp_roll[active].float()).clamp(-20.0, 20.0).exp()
    weight = torch.clamp(rho, max=tis_cap)
    clip_frac = (rho > tis_cap).float().mean().item()
    return -(weight * advantages[active].float() * lp_tr).mean(), clip_frac


def _cispo_loss(
    logp_train: torch.Tensor,
    logp_roll: torch.Tensor,
    advantages: torch.Tensor,
    active: torch.Tensor,
    clip_low: float,
    clip_high: float,
) -> tuple[torch.Tensor, float]:
    """CISPO: detached clipped IS weight keeps non-zero grad on fork tokens."""
    lp_tr = logp_train[active].float()
    rho = (lp_tr.detach() - logp_roll[active].float()).clamp(-20.0, 20.0).exp()
    lo, hi = 1.0 - clip_low, 1.0 + clip_high
    weight = torch.clamp(rho, lo, hi)
    clip_frac = ((rho < lo) | (rho > hi)).float().mean().item()
    return -(weight * advantages[active].float() * lp_tr).mean(), clip_frac


def _gspo_loss(
    logp_train: torch.Tensor,
    logp_roll: torch.Tensor,
    advantages: torch.Tensor,
    active: torch.Tensor,
    clip_low: float,
    clip_high: float,
    seq_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, float]:
    """GSPO: sequence-level geometric-mean ratio s_i averages out token jitter."""
    if seq_ids is None:
        if logp_train.ndim != 2:
            raise ValueError("seq_ids is required for 1D packed GSPO loss")
        seq_ids = torch.arange(logp_train.shape[0], device=logp_train.device).unsqueeze(1).expand_as(logp_train)
    flat_diff = (logp_train[active] - logp_roll[active]).float()
    flat_adv = advantages[active].float()
    flat_sid = seq_ids[active].reshape(-1)
    unique_ids = torch.unique(flat_sid, sorted=True)
    seq_losses: list[torch.Tensor] = []
    clipped_count = 0
    for sid in unique_ids:
        sel = flat_sid == sid
        s_i = flat_diff[sel].mean().clamp(-20.0, 20.0).exp()
        adv_i = flat_adv[sel].mean()
        s_clip = torch.clamp(s_i, 1.0 - clip_low, 1.0 + clip_high)
        surr1, surr2 = s_i * adv_i, s_clip * adv_i
        clipped_count += int((surr2 < surr1).item())
        seq_losses.append(-torch.minimum(surr1, surr2))
    return torch.stack(seq_losses).mean(), clipped_count / len(seq_losses)
