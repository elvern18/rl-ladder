"""Unit tests for bimodal synthetic workload and Countdown-4 RLVR task."""

import time

from rl_ladder.tasks.countdown import (
    CountdownPuzzle,
    format_countdown_prompt,
    generate_countdown_split,
    verify_countdown,
)
from rl_ladder.tasks.synthetic import expected_pad_waste, generate_bimodal_batch


def test_bimodal_synthetic_distribution_and_pad_waste() -> None:
    batch_a = generate_bimodal_batch(20, seed=0)
    batch_b = generate_bimodal_batch(20, seed=0)
    assert batch_a == batch_b
    n_long = sum(s.is_straggler for s in batch_a)
    assert n_long == 2
    assert sum(s.target_tokens == 256 for s in batch_a) == 18
    assert sum(s.target_tokens == 2048 for s in batch_a) == 2
    # Matches research.md F1: 4 x 256 + 1 x 2048 with prompt 64 -> 67.9% pad waste
    waste = expected_pad_waste([256, 256, 256, 256, 2048], prompt_len=64)
    assert abs(waste - 0.6788) < 0.002


def test_countdown_split_verifier_edge_cases_and_speed() -> None:
    train = generate_countdown_split("train", 20, seed=0)
    val = generate_countdown_split("val", 20, seed=0)
    train_keys = {(tuple(sorted(p.numbers)), p.target) for p in train}
    val_keys = {(tuple(sorted(p.numbers)), p.target) for p in val}
    assert train_keys != val_keys
    for p in train:
        assert "answer" in format_countdown_prompt(p)
        res = verify_countdown(f"Let's think. <answer>{p.solution}</answer>", p)
        assert res.exact_match and res.reward == 1.0

    frac_puzzle = CountdownPuzzle(0, (1, 3, 3, 2), 3, "((1 / 3) * 3) + 2")
    assert verify_countdown("<answer>((1 / 3) * 3) + 2</answer>", frac_puzzle).exact_match
    assert verify_countdown("no tags", frac_puzzle).reward == 0.0
    assert verify_countdown("<answer>__import__('os')</answer>", frac_puzzle).reward == 0.0
    assert verify_countdown("<answer>1 / (3 - 3) + 2</answer>", frac_puzzle).reward == 0.0
    assert verify_countdown("<answer>1 + 2</answer>", frac_puzzle).reason == "wrong_numbers"

    t0 = time.perf_counter()
    for _ in range(1000):
        verify_countdown("<answer>((1 / 3) * 3) + 2</answer>", frac_puzzle)
    ms_per_call = (time.perf_counter() - t0) * 1000.0 / 1000.0
    assert ms_per_call < 0.1, f"Verifier too slow: {ms_per_call:.4f} ms"
