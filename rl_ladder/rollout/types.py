"""Shared rollout data types used across HF, vLLM, and async engines."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Trajectory:
    """One prompt + sampled response + rollout-policy log-probs."""

    prompt_ids: list[int]
    response_ids: list[int]
    response_logprobs: list[float]
    response_text: str
    version: int = 0
    token_versions: list[int] | None = None

    @property
    def full_ids(self) -> list[int]:
        return self.prompt_ids + self.response_ids

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_ids)

    @property
    def response_len(self) -> int:
        return len(self.response_ids)


@dataclass(frozen=True)
class RolloutBatch:
    """Collection of generated trajectories plus measured rollout wall time."""

    trajectories: list[Trajectory]
    wall_s: float
    total_generated_tokens: int
