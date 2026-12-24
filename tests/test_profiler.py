"""Unit tests for 4-bucket RL profiler and straggler bubble accounting."""

import time

from rl_ladder.bench.profiler import (
    FourBucketProfiler,
    StepBreakdown,
    aggregate_breakdowns,
    capture_env_info,
    estimate_straggler_bubble,
)


def test_four_bucket_profiler_and_straggler_split() -> None:
    prof = FourBucketProfiler(sync_cuda=False)
    with prof.record("train"):
        time.sleep(0.005)
    prof.split_rollout_bubble(10.0, [256, 256, 256, 256, 2048])
    prof.add("weight_sync", 1.0)
    snap = prof.snapshot()
    assert snap.train_s >= 0.004
    assert abs(snap.rollout_s + snap.straggler_bubble_s - 10.0) < 1e-6
    pct = snap.percentages()
    assert abs(sum(pct.values()) - 100.0) < 1e-6
    # 4*256 + 2048 = 3072 useful vs 5*2048 = 10240 slots -> 30% active, 70% bubble
    active, bubble = estimate_straggler_bubble(10.0, [256, 256, 256, 256, 2048])
    assert abs(active - 3.0) < 1e-6 and abs(bubble - 7.0) < 1e-6


def test_aggregate_and_env_info() -> None:
    med = aggregate_breakdowns(
        [
            StepBreakdown(1.0, 2.0, 3.0, 4.0),
            StepBreakdown(2.0, 4.0, 6.0, 8.0),
            StepBreakdown(10.0, 20.0, 30.0, 40.0),
        ]
    )
    assert (med.rollout_s, med.straggler_bubble_s, med.train_s, med.weight_sync_s) == (2.0, 4.0, 6.0, 8.0)
    info = capture_env_info()
    assert "python" in info and "torch" in info
