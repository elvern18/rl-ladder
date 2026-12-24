"""Benchmarks and RLVR tasks: bimodal synthetic workload + Countdown-4 canary."""

from rl_ladder.tasks.countdown import (
    CountdownPuzzle,
    CountdownResult,
    format_countdown_prompt,
    generate_countdown_split,
    verify_countdown,
)
from rl_ladder.tasks.synthetic import (
    SyntheticSample,
    expected_pad_waste,
    generate_bimodal_batch,
)

__all__ = [
    "CountdownPuzzle",
    "CountdownResult",
    "SyntheticSample",
    "expected_pad_waste",
    "format_countdown_prompt",
    "generate_bimodal_batch",
    "generate_countdown_split",
    "verify_countdown",
]
