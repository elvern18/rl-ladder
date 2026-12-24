"""CPU unit tests for live_pool.py data structures and token-id parsing."""

from rl_ladder.async_engine.live_pool import LivePartialSlot, _parse_token_id


def test_live_partial_slot_tracks_multi_version_chunks() -> None:
    slot = LivePartialSlot(prompt_id=0, prompt_text="Solve: ", target_tokens=5)
    slot.generated_text += "a b"
    slot.token_ids.extend([10, 11])
    slot.token_logprobs.extend([-0.2, -0.3])
    slot.token_versions.extend([0, 0])
    assert slot.remaining == 3 and not slot.done
    assert slot.full_prompt() == "Solve: a b"
    slot.token_ids.extend([12, 13, 14])
    slot.token_logprobs.extend([-0.1, -0.1, -0.1])
    slot.token_versions.extend([1, 1, 1])
    assert slot.done
    traj = slot.to_trajectory(prompt_ids=[1, 2])
    assert traj.version == 1
    assert traj.token_versions == [0, 0, 1, 1, 1]
    assert _parse_token_id("token_id:4219") == 4219
    assert _parse_token_id("hello") == 0
