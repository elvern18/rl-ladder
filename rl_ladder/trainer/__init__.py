"""Trainer core: 1D sequence packing, chunked FP32 log-probs, and RL losses."""

from rl_ladder.trainer.losses import (
    LossOutput,
    compute_group_advantages,
    compute_mismatch_telemetry,
    compute_rl_loss,
)
from rl_ladder.trainer.packing import (
    PACKED_SDPA_NAME,
    PackedBatch,
    chunked_logprobs,
    pack_sequences,
    register_packed_sdpa,
    use_packed_sdpa,
)

__all__ = [
    "LossOutput",
    "PACKED_SDPA_NAME",
    "PackedBatch",
    "chunked_logprobs",
    "compute_group_advantages",
    "compute_mismatch_telemetry",
    "compute_rl_loss",
    "pack_sequences",
    "register_packed_sdpa",
    "use_packed_sdpa",
]
