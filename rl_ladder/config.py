"""Declarative RLConfig driving all rl-ladder rungs via ablation flags."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

RolloutBackend = Literal["hf", "vllm"]
SleepMode = Literal["none", "level1", "level2"]
SyncMethod = Literal["none", "disk", "ipc", "lora", "xor_delta", "nccl"]
RolloutDtype = Literal["bf16", "fp8", "fp8_kv", "fp16"]
TrainDtype = Literal["bf16", "fp16"]
LossMode = Literal["grpo", "tis", "cispo", "gspo"]
StragglerPolicy = Literal["wait", "abort", "partial"]

ALL_SEVEN_LINEARS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True)
class RLConfig:
    """Single source of truth for every rung's systems and loss knobs."""

    rung: str = "R0"
    model_name: str = "Qwen/Qwen3-1.7B"
    rollout_backend: RolloutBackend = "hf"
    sleep_mode: SleepMode = "none"
    lora_enabled: bool = True
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_targets: tuple[str, ...] = ALL_SEVEN_LINEARS
    lr: float = 1e-4
    pack_sequences: bool = False
    chunked_logprob_size: int = 0
    sync_method: SyncMethod = "none"
    rollout_dtype: RolloutDtype = "bf16"
    train_dtype: TrainDtype = "bf16"
    loss_mode: LossMode = "grpo"
    fp32_lm_head: bool = False
    async_mode: bool = False
    max_staleness: int = 0
    straggler_policy: StragglerPolicy = "wait"
    group_size: int = 4
    batch_prompts: int = 4
    max_new_tokens: int = 256
    temperature: float = 1.0
    clip_low: float = 0.2
    clip_high: float = 0.2
    tis_cap: float = 2.0
    kl_coef: float = 0.0
    grad_clip: float = 1.0
    gpu_memory_utilization: float = 0.85
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize config to JSON-safe dict."""
        data = asdict(self)
        data["lora_targets"] = list(self.lora_targets)
        return data

    def with_overrides(self, **kwargs: Any) -> RLConfig:
        """Return a copy with selected fields replaced."""
        return replace(self, **kwargs)

    @classmethod
    def for_rung(cls, rung: str, **overrides: Any) -> RLConfig:
        """Build the canonical preset for a named rung (R0-R7)."""
        key = rung.upper()
        if key not in _RUNG_PRESETS:
            valid = ", ".join(sorted(_RUNG_PRESETS))
            raise ValueError(f"Unknown rung {rung!r}; choose from {valid}")
        return cls(**_RUNG_PRESETS[key]).with_overrides(**overrides)


_RUNG_PRESETS: dict[str, dict[str, Any]] = {
    "R0": dict(
        rung="R0",
        rollout_backend="hf",
        sleep_mode="none",
        pack_sequences=False,
        chunked_logprob_size=0,
        sync_method="none",
    ),
    "R1": dict(
        rung="R1",
        rollout_backend="vllm",
        sleep_mode="level2",
        pack_sequences=False,
        chunked_logprob_size=0,
        sync_method="disk",
    ),
    "R2": dict(
        rung="R2",
        rollout_backend="vllm",
        sleep_mode="level2",
        lora_enabled=True,
        lora_rank=16,
        lora_alpha=32.0,
        lr=1e-4,
        pack_sequences=True,
        chunked_logprob_size=256,
        sync_method="disk",
    ),
    "R3": dict(
        rung="R3",
        rollout_backend="vllm",
        sleep_mode="level2",
        pack_sequences=True,
        chunked_logprob_size=256,
        sync_method="lora",
    ),
    "R4": dict(
        rung="R4",
        rollout_backend="vllm",
        sleep_mode="level2",
        pack_sequences=True,
        chunked_logprob_size=256,
        sync_method="lora",
        rollout_dtype="fp8",
    ),
    "R5": dict(
        rung="R5",
        rollout_backend="vllm",
        sleep_mode="level2",
        pack_sequences=True,
        chunked_logprob_size=256,
        sync_method="lora",
        rollout_dtype="fp8",
        loss_mode="cispo",
        fp32_lm_head=True,
    ),
    "R6": dict(
        rung="R6",
        rollout_backend="vllm",
        sleep_mode="none",
        pack_sequences=True,
        chunked_logprob_size=256,
        sync_method="nccl",
        loss_mode="cispo",
        fp32_lm_head=True,
        async_mode=True,
        max_staleness=2,
        straggler_policy="partial",
    ),
    "R7": dict(
        rung="R7",
        rollout_backend="vllm",
        sleep_mode="none",
        pack_sequences=True,
        chunked_logprob_size=256,
        sync_method="nccl",
        loss_mode="cispo",
        fp32_lm_head=True,
        async_mode=True,
        max_staleness=2,
        straggler_policy="partial",
    ),
}
