"""R1-R5 colocated vLLM 0.34.0 rollout backend with native sleep/wake and FP8."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from rl_ladder.config import RLConfig
from rl_ladder.rollout.types import RolloutBatch, Trajectory


class VLLMRolloutEngine:
    """Colocated vLLM 0.34.0 rollout engine with sleep L1/L2, LoRA, and FP8."""

    def __init__(self, cfg: RLConfig, max_model_len: int = 3072) -> None:
        from vllm import LLM

        self.cfg = cfg
        self.asleep = False
        self.active_lora_request: Any = None
        kwargs = _build_vllm_kwargs(cfg, max_model_len)
        self.llm = LLM(**kwargs)
        self.tokenizer = self.llm.get_tokenizer()

    def sleep(self, level: int | None = None) -> float:
        """Put vLLM to sleep (L1=CPU offload, L2=discard weights+KV). Returns sec."""
        if self.asleep:
            return 0.0
        lvl = level if level is not None else (2 if self.cfg.sleep_mode == "level2" else 1)
        t0 = time.perf_counter()
        self.llm.sleep(level=lvl)
        self.asleep = True
        return time.perf_counter() - t0

    def wake_up(self, tags: list[str] | None = None) -> float:
        """Wake vLLM weights and/or kv_cache without recapturing CUDA Graphs."""
        t0 = time.perf_counter()
        self.llm.wake_up(tags=tags)
        if tags is None or "kv_cache" in tags:
            self.asleep = False
        return time.perf_counter() - t0

    def set_lora_request(self, lora_request: Any) -> None:
        """Bind a new hot-swapped LoRARequest for subsequent generate() calls."""
        self.active_lora_request = lora_request

    def generate(
        self,
        prompts: Sequence[str],
        max_new_tokens: int,
        temperature: float = 1.0,
        exact_lengths: Sequence[int] | None = None,
        version: int = 0,
    ) -> RolloutBatch:
        """Generate batch in vLLM and extract exact per-token log pi_roll."""
        params = _build_sampling_params(prompts, max_new_tokens, temperature, exact_lengths)
        gen_kwargs: dict[str, Any] = {"use_tqdm": False}
        if self.active_lora_request is not None:
            gen_kwargs["lora_request"] = self.active_lora_request
        t0 = time.perf_counter()
        outputs = self.llm.generate(list(prompts), params, **gen_kwargs)
        wall_s = time.perf_counter() - t0
        return _unpack_vllm_outputs(outputs, version, wall_s)


def _build_vllm_kwargs(cfg: RLConfig, max_model_len: int) -> dict[str, Any]:
    """Translate RLConfig flags into vLLM 0.34.0 LLM(...) constructor kwargs."""
    dtype = "float16" if cfg.rollout_dtype == "fp16" else "bfloat16"
    kwargs: dict[str, Any] = {
        "model": cfg.model_name,
        "dtype": dtype,
        "gpu_memory_utilization": cfg.gpu_memory_utilization,
        "max_model_len": max_model_len,
        "enable_sleep_mode": cfg.sleep_mode != "none",
        "enable_prefix_caching": True,
        "seed": cfg.seed,
    }
    if cfg.sync_method == "lora":
        kwargs["enable_lora"] = True
        kwargs["max_lora_rank"] = max(cfg.lora_rank, 16)
        kwargs["max_loras"] = 2
    if cfg.rollout_dtype in ("fp8", "fp8_kv"):
        kwargs["quantization"] = "fp8"
    if cfg.rollout_dtype == "fp8_kv":
        kwargs["kv_cache_dtype"] = "fp8"
    if cfg.sync_method == "ipc":
        import os

        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    return kwargs


def _build_sampling_params(
    prompts: Sequence[str],
    max_new_tokens: int,
    temperature: float,
    exact_lengths: Sequence[int] | None,
) -> Any:
    """Build single or per-request SamplingParams with logprobs=1."""
    from vllm import SamplingParams

    if exact_lengths is None:
        return SamplingParams(
            temperature=temperature, top_p=1.0, max_tokens=max_new_tokens, logprobs=1
        )
    return [
        SamplingParams(
            temperature=temperature,
            top_p=1.0,
            min_tokens=length,
            max_tokens=length,
            ignore_eos=True,
            logprobs=1,
        )
        for length in exact_lengths
    ]


def _unpack_vllm_outputs(outputs: Sequence[Any], version: int, wall_s: float) -> RolloutBatch:
    """Convert vLLM RequestOutput list into RolloutBatch with exact log pi_roll."""
    trajs: list[Trajectory] = []
    total_toks = 0
    for req_out in outputs:
        p_ids = list(req_out.prompt_token_ids)
        comp = req_out.outputs[0]
        r_ids = list(comp.token_ids)
        r_lps = [
            float(lp_dict[tid].logprob) if (lp_dict and tid in lp_dict) else 0.0
            for tid, lp_dict in zip(r_ids, comp.logprobs or [], strict=True)
        ]
        trajs.append(Trajectory(p_ids, r_ids, r_lps, comp.text, version=version))
        total_toks += len(r_ids)
    return RolloutBatch(trajectories=trajs, wall_s=wall_s, total_generated_tokens=total_toks)
