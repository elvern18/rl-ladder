"""Unit tests for GRPO, TIS, CISPO, GSPO losses and mismatch telemetry."""

import math

import torch

from rl_ladder.trainer.losses import (
    compute_group_advantages,
    compute_rl_loss,
)


def test_group_advantages_handles_zero_variance() -> None:
    rewards = torch.tensor([1.0, 0.0, 0.5, 0.5])
    adv = compute_group_advantages(rewards, group_size=2)
    assert adv[0] > 0 and adv[1] < 0
    assert torch.allclose(adv[2:], torch.zeros(2), atol=1e-5)
    assert not torch.isnan(adv).any()


def test_fork_token_rho_3_grpo_zeroes_grad_while_cispo_and_tis_keep_grad() -> None:
    """At rho=3.0 and A=+1.0, GRPO drops the fork token; CISPO/TIS keep bounded grad."""
    logp_roll = torch.tensor([-2.0])
    adv = torch.tensor([1.0])
    mask = torch.tensor([True])
    lp_grpo = torch.tensor([-2.0 + math.log(3.0)], requires_grad=True)
    out_grpo = compute_rl_loss(lp_grpo, logp_roll, adv, mask, mode="grpo", clip_high=0.2)
    out_grpo.loss.backward()
    assert abs(lp_grpo.grad.item()) < 1e-6
    assert out_grpo.clip_frac == 1.0
    assert abs(out_grpo.max_rho - 3.0) < 1e-4

    lp_cispo = torch.tensor([-2.0 + math.log(3.0)], requires_grad=True)
    out_cispo = compute_rl_loss(lp_cispo, logp_roll, adv, mask, mode="cispo", clip_high=0.2)
    out_cispo.loss.backward()
    assert abs(lp_cispo.grad.item() - (-1.2)) < 1e-5

    lp_tis = torch.tensor([-2.0 + math.log(3.0)], requires_grad=True)
    out_tis = compute_rl_loss(lp_tis, logp_roll, adv, mask, mode="tis", tis_cap=2.0)
    out_tis.loss.backward()
    assert abs(lp_tis.grad.item() - (-2.0)) < 1e-5


def test_gspo_sequence_level_ratio_averages_token_jitter_packed_and_2d() -> None:
    # One noisy token (+0.5) + three slightly negative tokens (-0.1) -> mean +0.05 -> s_i=1.051
    diffs = torch.tensor([0.5, -0.1, -0.1, -0.1])
    logp_roll = torch.tensor([-1.0, -1.0, -1.0, -1.0])
    lp_packed = (logp_roll + diffs).clone().requires_grad_(True)
    adv = torch.ones(4)
    mask = torch.ones(4, dtype=torch.bool)
    seq_ids = torch.zeros(4, dtype=torch.long)
    out_packed = compute_rl_loss(
        lp_packed, logp_roll, adv, mask, mode="gspo", clip_high=0.2, seq_ids=seq_ids
    )
    out_packed.loss.backward()
    assert out_packed.clip_frac == 0.0
    expected_s = math.exp(0.05)
    assert torch.allclose(lp_packed.grad, torch.full((4,), -expected_s / 4.0), atol=1e-5)

    lp_2d = (logp_roll + diffs).unsqueeze(0).clone().requires_grad_(True)
    out_2d = compute_rl_loss(
        lp_2d, logp_roll.unsqueeze(0), adv.unsqueeze(0), mask.unsqueeze(0), mode="gspo", clip_high=0.2
    )
    assert torch.allclose(out_2d.loss, out_packed.loss, atol=1e-6)
