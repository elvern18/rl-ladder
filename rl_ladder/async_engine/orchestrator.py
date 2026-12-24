"""R6 disaggregated async streaming orchestrator (bounded staleness + partial rollouts).

Separates Rollout Pool from Trainer Pool with a bounded queue enforcing
v_train - v_traj <= max_staleness (Delta), supporting wait, /abort_request,
and AReaL-style interruptible partial rollouts with per-token version tracking.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from rl_ladder.config import StragglerPolicy
from rl_ladder.rollout.types import Trajectory


@dataclass
class PartialState:
    """In-flight trajectory paused mid-generation during a weight version bump."""

    prompt_id: int
    prompt_ids: list[int]
    target_tokens: int
    generated_ids: list[int] = field(default_factory=list)
    generated_logprobs: list[float] = field(default_factory=list)
    token_versions: list[int] = field(default_factory=list)
    resume_count: int = 0

    def append_chunk(self, ids: list[int], lps: list[float], version: int) -> None:
        """Append tokens produced under policy version."""
        self.generated_ids.extend(ids)
        self.generated_logprobs.extend(lps)
        self.token_versions.extend([version] * len(ids))

    @property
    def is_complete(self) -> bool:
        return len(self.generated_ids) >= self.target_tokens

    def to_trajectory(self, text: str = "") -> Trajectory:
        """Finalize into a Trajectory carrying per-token version history.

        Uses the tail (latest) version for queue freshness while preserving
        every token's exact generating version for stale-prefix masking.
        """
        tail_ver = self.token_versions[-1] if self.token_versions else 0
        return Trajectory(
            prompt_ids=list(self.prompt_ids),
            response_ids=list(self.generated_ids),
            response_logprobs=list(self.generated_logprobs),
            response_text=text,
            version=tail_ver,
            token_versions=list(self.token_versions),
        )


@dataclass
class AsyncStats:
    """Fleet-level telemetry for R6 staleness and straggler sweeps."""

    completed: int = 0
    dropped_stale: int = 0
    aborted_stragglers: int = 0
    partial_resumes: int = 0
    stale_tokens_masked: int = 0
    total_tokens: int = 0
    completed_lengths: list[int] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        mean_len = (
            sum(self.completed_lengths) / len(self.completed_lengths)
            if self.completed_lengths
            else 0.0
        )
        return {
            "completed": self.completed,
            "dropped_stale": self.dropped_stale,
            "aborted_stragglers": self.aborted_stragglers,
            "partial_resumes": self.partial_resumes,
            "stale_token_frac": round(self.stale_tokens_masked / max(self.total_tokens, 1), 4),
            "mean_completed_len": round(mean_len, 1),
        }


class BoundedStalenessQueue:
    """Thread-safe queue enforcing v_train - v_traj <= max_staleness (Delta)."""

    def __init__(self, max_size: int, max_staleness: int) -> None:
        self.max_size = max_size
        self.max_staleness = max_staleness
        self._buf: deque[Trajectory] = deque()
        self._cond = threading.Condition()
        self.dropped_stale = 0

    def push(self, traj: Trajectory, trainer_version: int) -> bool:
        """Enqueue trajectory if within staleness bound; drop if already stale."""
        with self._cond:
            if trainer_version - traj.version > self.max_staleness:
                self.dropped_stale += 1
                return False
            while len(self._buf) >= self.max_size:
                self._cond.wait(timeout=0.05)
            self._buf.append(traj)
            self._cond.notify_all()
            return True

    def pop_batch(self, batch_size: int, trainer_version: int, timeout: float = 5.0) -> list[Trajectory]:
        """Pop up to batch_size non-stale trajectories (dropping stale head items)."""
        deadline = time.perf_counter() + timeout
        out: list[Trajectory] = []
        with self._cond:
            while len(out) < batch_size:
                self._drain_valid(out, batch_size, trainer_version)
                if len(out) >= batch_size:
                    break
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=min(remaining, 0.05))
            self._cond.notify_all()
        return out

    def _drain_valid(self, out: list[Trajectory], limit: int, trainer_version: int) -> None:
        """Move valid items into out while discarding items older than Delta."""
        while self._buf and len(out) < limit:
            item = self._buf.popleft()
            if trainer_version - item.version > self.max_staleness:
                self.dropped_stale += 1
                continue
            out.append(item)

    def __len__(self) -> int:
        with self._cond:
            return len(self._buf)


def mask_stale_tokens(
    traj: Trajectory,
    trainer_version: int,
    max_staleness: int,
) -> list[bool]:
    """Build per-token keep mask for multi-version partial rollouts (AReaL)."""
    if traj.token_versions is None:
        keep = (trainer_version - traj.version) <= max_staleness
        return [keep] * traj.response_len
    return [(trainer_version - v) <= max_staleness for v in traj.token_versions]


def run_async_dry_run(
    lengths: list[int],
    batch_size: int,
    max_staleness: int,
    straggler_policy: StragglerPolicy,
    chunk_tokens: int = 256,
    num_steps: int = 4,
) -> dict[str, Any]:
    """Deterministic local dry-run of R6 staleness and straggler policies."""
    q = BoundedStalenessQueue(max_size=batch_size * 4, max_staleness=max_staleness)
    stats = AsyncStats()
    inflight: list[PartialState] = []
    next_id, trainer_ver = 0, 0
    for _ in range(num_steps):
        inflight, next_id = _refill_inflight(inflight, lengths, batch_size, next_id)
        inflight = _advance_rollout_pool(
            inflight, q, stats, trainer_ver, batch_size, straggler_policy, chunk_tokens
        )
        _consume_batch(q, stats, batch_size, trainer_ver, max_staleness)
        trainer_ver += 1
    stats.dropped_stale += q.dropped_stale
    return {
        "max_staleness": max_staleness, "straggler_policy": straggler_policy,
        "trainer_version_end": trainer_ver, **stats.summary(),
    }


def _consume_batch(
    q: BoundedStalenessQueue, stats: AsyncStats, batch_size: int, trainer_ver: int, max_staleness: int
) -> None:
    """Pop one trainer batch and tally stale-masked tokens."""
    for traj in q.pop_batch(batch_size, trainer_version=trainer_ver, timeout=0.5):
        keep = mask_stale_tokens(traj, trainer_ver, max_staleness)
        stats.total_tokens += len(keep)
        stats.stale_tokens_masked += sum(not k for k in keep)


def _refill_inflight(
    inflight: list[PartialState],
    lengths: list[int],
    batch_size: int,
    next_id: int,
) -> tuple[list[PartialState], int]:
    """Ensure rollout pool has at least batch_size active slots."""
    while len(inflight) < batch_size:
        target = lengths[next_id % len(lengths)]
        inflight.append(PartialState(next_id, [1, 2, 3, 4], target))
        next_id += 1
    return inflight, next_id


def _advance_rollout_pool(
    inflight: list[PartialState],
    q: BoundedStalenessQueue,
    stats: AsyncStats,
    version: int,
    batch_size: int,
    policy: StragglerPolicy,
    chunk_tokens: int,
) -> list[PartialState]:
    """Advance in-flight slots by 1 decode window under wait, abort, or partial."""
    still_running: list[PartialState] = []
    ready_this_round = 0
    for slot in inflight:
        step_toks = slot.target_tokens - len(slot.generated_ids) if policy == "wait" else min(chunk_tokens, slot.target_tokens - len(slot.generated_ids))
        slot.append_chunk([7] * step_toks, [-0.5] * step_toks, version)
        if slot.is_complete:
            traj = slot.to_trajectory()
            if q.push(traj, version):
                stats.completed += 1
                stats.completed_lengths.append(traj.response_len)
                ready_this_round += 1
            continue
        if policy == "abort":
            stats.aborted_stragglers += 1
            continue
        slot.resume_count += 1
        stats.partial_resumes += 1
        still_running.append(slot)
    return still_running
