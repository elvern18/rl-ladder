"""4-bucket RL step profiler: rollout, straggler_bubble, train, weight_sync."""

from __future__ import annotations

import statistics
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

BUCKETS = ("rollout", "straggler_bubble", "train", "weight_sync")


@dataclass(frozen=True)
class StepBreakdown:
    """Exact wall-clock seconds and percentages across the 4 RL buckets."""

    rollout_s: float
    straggler_bubble_s: float
    train_s: float
    weight_sync_s: float

    @property
    def total_s(self) -> float:
        return self.rollout_s + self.straggler_bubble_s + self.train_s + self.weight_sync_s

    def percentages(self) -> dict[str, float]:
        """Return bucket percentages summing to 100.0 (or 0.0 if empty)."""
        total = self.total_s
        if total <= 0:
            return {b: 0.0 for b in BUCKETS}
        return {
            "rollout": 100.0 * self.rollout_s / total,
            "straggler_bubble": 100.0 * self.straggler_bubble_s / total,
            "train": 100.0 * self.train_s / total,
            "weight_sync": 100.0 * self.weight_sync_s / total,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize seconds, total, and percentages."""
        return {
            "seconds": {
                "rollout": round(self.rollout_s, 6),
                "straggler_bubble": round(self.straggler_bubble_s, 6),
                "train": round(self.train_s, 6),
                "weight_sync": round(self.weight_sync_s, 6),
                "total": round(self.total_s, 6),
            },
            "pct": {k: round(v, 2) for k, v in self.percentages().items()},
        }


class FourBucketProfiler:
    """Accumulates synchronized GPU/wall-clock time into the 4 RL buckets."""

    def __init__(self, sync_cuda: bool = True) -> None:
        self.sync_cuda = sync_cuda and torch.cuda.is_available()
        self._totals: dict[str, float] = {b: 0.0 for b in BUCKETS}

    def _sync(self) -> None:
        if self.sync_cuda:
            torch.cuda.synchronize()

    @contextmanager
    def record(self, bucket: str) -> Iterator[None]:
        """Time a code block and add elapsed seconds to bucket."""
        if bucket not in self._totals:
            raise ValueError(f"Unknown bucket {bucket!r}; expected one of {BUCKETS}")
        self._sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._sync()
            self._totals[bucket] += time.perf_counter() - t0

    def add(self, bucket: str, seconds: float) -> None:
        """Manually attribute seconds to a bucket (e.g., rollout/bubble split)."""
        if bucket not in self._totals:
            raise ValueError(f"Unknown bucket {bucket!r}; expected one of {BUCKETS}")
        if seconds < 0:
            raise ValueError(f"seconds must be >= 0, got {seconds}")
        self._totals[bucket] += seconds

    def split_rollout_bubble(self, total_rollout_s: float, token_lengths: Sequence[int]) -> None:
        """Decompose synchronous rollout wall time into active decode vs straggler bubble."""
        active_s, bubble_s = estimate_straggler_bubble(total_rollout_s, token_lengths)
        self.add("rollout", active_s)
        self.add("straggler_bubble", bubble_s)

    def snapshot(self) -> StepBreakdown:
        """Return immutable StepBreakdown of accumulated times."""
        return StepBreakdown(
            rollout_s=self._totals["rollout"],
            straggler_bubble_s=self._totals["straggler_bubble"],
            train_s=self._totals["train"],
            weight_sync_s=self._totals["weight_sync"],
        )

    def reset(self) -> None:
        """Zero all 4 buckets for the next RL step."""
        self._totals = {b: 0.0 for b in BUCKETS}


def estimate_straggler_bubble(
    total_rollout_s: float,
    token_lengths: Sequence[int],
) -> tuple[float, float]:
    """Split sync rollout time into (active_s, straggler_bubble_s).

    In a lockstep batch where slots wait for max(L_i) tokens, average slot
    utilization is mean(L_i) / max(L_i); the idle fraction is the bubble.
    """
    if not token_lengths or total_rollout_s <= 0:
        return max(total_rollout_s, 0.0), 0.0
    max_len = max(token_lengths)
    if max_len <= 0:
        return total_rollout_s, 0.0
    util = sum(token_lengths) / (max_len * len(token_lengths))
    active = total_rollout_s * util
    return active, total_rollout_s - active


def aggregate_breakdowns(steps: Sequence[StepBreakdown]) -> StepBreakdown:
    """Compute element-wise median StepBreakdown across multiple steps/seeds."""
    if not steps:
        return StepBreakdown(0.0, 0.0, 0.0, 0.0)
    return StepBreakdown(
        rollout_s=statistics.median(s.rollout_s for s in steps),
        straggler_bubble_s=statistics.median(s.straggler_bubble_s for s in steps),
        train_s=statistics.median(s.train_s for s in steps),
        weight_sync_s=statistics.median(s.weight_sync_s for s in steps),
    )


def capture_env_info() -> dict[str, Any]:
    """Capture GPU, driver, CUDA, Python, torch, transformers, and vLLM versions."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    for pkg in ("transformers", "vllm", "safetensors", "zstandard", "numpy"):
        try:
            mod = __import__(pkg)
            info[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            info[pkg] = None
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_vram_mib"] = round(torch.cuda.get_device_properties(0).total_memory / (1024**2))
    info["driver_version"] = _query_driver_version()
    return info


def _query_driver_version() -> str | None:
    """Query NVIDIA driver version via nvidia-smi without failing on CPU hosts."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
        )
        return out.strip().splitlines()[0] if out.strip() else None
    except Exception:
        return None
