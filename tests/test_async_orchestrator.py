"""CPU unit tests for R6 async staleness queue, /abort_request, and partial rollouts."""

from rl_ladder.async_engine.orchestrator import (
    BoundedStalenessQueue,
    PartialState,
    mask_stale_tokens,
    run_async_dry_run,
)
from rl_ladder.rollout.types import Trajectory


def test_bounded_staleness_queue_drops_old_versions() -> None:
    q = BoundedStalenessQueue(max_size=8, max_staleness=1)
    t_old = Trajectory([1, 2], [3, 4], [-0.5, -0.5], "old", version=0)
    t_fresh = Trajectory([1, 2], [5, 6], [-0.4, -0.4], "fresh", version=2)
    assert not q.push(t_old, trainer_version=2)  # 2 - 0 = 2 > 1 -> dropped
    assert q.push(t_fresh, trainer_version=2)
    popped = q.pop_batch(1, trainer_version=3, timeout=0.2)
    assert len(popped) == 1 and popped[0].response_text == "fresh"
    assert q.dropped_stale == 1


def test_partial_rollout_tracks_per_token_versions_and_masks_stale_prefix() -> None:
    slot = PartialState(prompt_id=0, prompt_ids=[1, 2], target_tokens=6)
    slot.append_chunk([10, 11], [-1.0, -1.0], version=0)
    slot.append_chunk([12, 13, 14, 15], [-0.5] * 4, version=2)
    traj = slot.to_trajectory()
    assert traj.token_versions == [0, 0, 2, 2, 2, 2]
    # At trainer_version=3 with max_staleness=1: v=0 tokens are stale (3-0=3 > 1), v=2 kept!
    keep = mask_stale_tokens(traj, trainer_version=3, max_staleness=1)
    assert keep == [False, False, True, True, True, True]


def test_async_dry_run_wait_vs_abort_vs_partial_length_bias() -> None:
    lengths = [256] * 9 + [2048]
    res_wait = run_async_dry_run(lengths, batch_size=10, max_staleness=0, straggler_policy="wait")
    res_abort = run_async_dry_run(lengths, batch_size=10, max_staleness=2, straggler_policy="abort")
    res_partial = run_async_dry_run(lengths, batch_size=10, max_staleness=2, straggler_policy="partial", num_steps=10)
    assert res_abort["aborted_stragglers"] > 0
    assert res_abort["mean_completed_len"] == 256.0  # /abort_request biases away from long seqs!
    assert res_partial["partial_resumes"] > 0
    assert res_partial["mean_completed_len"] > 256.0  # partial rollouts preserve 2048-tok seqs!
    assert res_wait["mean_completed_len"] > 256.0
