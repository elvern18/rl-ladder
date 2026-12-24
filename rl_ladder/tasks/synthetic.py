"""Deterministic bimodal length workload (90% 256-tok / 10% 2,048-tok stragglers)."""

from __future__ import annotations

import random
from dataclasses import dataclass

_TOPICS = (
    "distributed consensus",
    "GPU memory hierarchies",
    "compiler loop tiling",
    "paged virtual memory",
    "asynchronous queues",
    "floating-point rounding",
    "network congestion control",
    "cache coherence protocols",
)


@dataclass(frozen=True)
class SyntheticSample:
    """One synthetic rollout request with exact target decode length."""

    sample_id: int
    prompt: str
    target_tokens: int
    is_straggler: bool


def generate_bimodal_batch(
    num_samples: int,
    seed: int = 0,
    short_len: int = 256,
    long_len: int = 2048,
    straggler_frac: float = 0.10,
) -> list[SyntheticSample]:
    """Generate a deterministic bimodal batch with exact straggler count."""
    if num_samples <= 0:
        return []
    rng = random.Random(seed)
    n_long = max(1, round(num_samples * straggler_frac)) if straggler_frac > 0 else 0
    n_long = min(n_long, num_samples)
    flags = [True] * n_long + [False] * (num_samples - n_long)
    rng.shuffle(flags)
    return [_make_sample(idx, is_long, short_len, long_len, rng) for idx, is_long in enumerate(flags)]


def _make_sample(
    idx: int,
    is_long: bool,
    short_len: int,
    long_len: int,
    rng: random.Random,
) -> SyntheticSample:
    """Create a deterministic prompt that produces diverse prefixes per sample."""
    topic = _TOPICS[(idx + rng.randrange(len(_TOPICS))) % len(_TOPICS)]
    salt = rng.randrange(1000, 9999)
    prompt = (
        f"[case-{salt}] Explain {topic} step by step with concrete numeric "
        f"examples, trade-offs, and failure modes."
    )
    return SyntheticSample(
        sample_id=idx,
        prompt=prompt,
        target_tokens=long_len if is_long else short_len,
        is_straggler=is_long,
    )


def expected_pad_waste(lengths: list[int], prompt_len: int = 64) -> float:
    """Return fraction of padded batch tokens wasted on padding [0, 1)."""
    if not lengths:
        return 0.0
    totals = [prompt_len + length for length in lengths]
    padded = max(totals) * len(totals)
    return 1.0 - (sum(totals) / padded)
