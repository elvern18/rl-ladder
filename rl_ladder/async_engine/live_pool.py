"""Live disaggregated async HTTP rollout pool (local 1-GPU + 4x H100).

Drives one or more vLLM OpenAI HTTP servers concurrently with asyncio + httpx,
supporting wait, /abort tail cutoff, AReaL-style interruptible partial rollouts,
and live runtime LoRA adapter hot-swap via /v1/load_lora_adapter.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from rl_ladder.config import StragglerPolicy
from rl_ladder.rollout.types import Trajectory


@dataclass
class LivePartialSlot:
    """Tracks one in-flight HTTP trajectory across partial-rollout resumes."""

    prompt_id: int
    prompt_text: str
    target_tokens: int
    generated_text: str = ""
    token_ids: list[int] = field(default_factory=list)
    token_logprobs: list[float] = field(default_factory=list)
    token_versions: list[int] = field(default_factory=list)
    resumes: int = 0

    @property
    def remaining(self) -> int:
        return max(self.target_tokens - len(self.token_ids), 0)

    @property
    def done(self) -> bool:
        return self.remaining == 0

    def full_prompt(self) -> str:
        return self.prompt_text + self.generated_text

    def to_trajectory(self, prompt_ids: list[int]) -> Trajectory:
        tail_ver = self.token_versions[-1] if self.token_versions else 0
        return Trajectory(
            prompt_ids=prompt_ids,
            response_ids=list(self.token_ids),
            response_logprobs=list(self.token_logprobs),
            response_text=self.generated_text,
            version=tail_ver,
            token_versions=list(self.token_versions),
        )


async def request_completion(
    client: httpx.AsyncClient,
    base_url: str,
    model_name: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 1.0,
    ignore_eos: bool = True,
) -> tuple[str, list[int], list[float]]:
    """Call vLLM /v1/completions and return (text, token_ids, logprobs)."""
    payload: dict[str, Any] = {
        "model": model_name,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "logprobs": 1,
        "ignore_eos": ignore_eos,
        "return_tokens_as_token_ids": True,
    }
    resp = await client.post(f"{base_url.rstrip('/')}/v1/completions", json=payload)
    resp.raise_for_status()
    choice = resp.json()["choices"][0]
    lp_obj = choice.get("logprobs") or {}
    raw_toks = lp_obj.get("tokens") or []
    t_ids = [_parse_token_id(t) for t in raw_toks]
    t_lps = [float(x) for x in (lp_obj.get("token_logprobs") or [0.0] * len(t_ids))]
    return str(choice.get("text", "")), t_ids, t_lps


def _parse_token_id(tok: str) -> int:
    """Parse vLLM 'token_id:1234' string into int token ID (0 fallback)."""
    if isinstance(tok, str) and tok.startswith("token_id:"):
        return int(tok.split(":", 1)[1])
    return 0


async def hot_swap_lora_http(
    client: httpx.AsyncClient,
    base_urls: list[str],
    lora_name: str,
    lora_path: str,
) -> float:
    """Load a newly exported LoRA adapter into all live vLLM HTTP servers."""
    t0 = time.perf_counter()
    payload = {"lora_name": lora_name, "lora_path": lora_path}
    tasks = [client.post(f"{u.rstrip('/')}/v1/load_lora_adapter", json=payload) for u in base_urls]
    responses = await asyncio.gather(*tasks)
    for r in responses:
        r.raise_for_status()
    return time.perf_counter() - t0


async def run_live_policy_round(
    base_urls: list[str], model_name: str, prompts: list[str], target_lengths: list[int],
    policy: StragglerPolicy, chunk_tokens: int = 256, abort_quorum_frac: float = 0.85,
    on_version_bump: Any = None,
) -> dict[str, Any]:
    """Execute one real HTTP bimodal round under wait, abort, or partial policy."""
    slots = [LivePartialSlot(i, p, ln) for i, (p, ln) in enumerate(zip(prompts, target_lengths, strict=True))]
    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as client:
        if policy == "wait":
            res = await _run_wait_round(client, base_urls, model_name, slots)
        elif policy == "abort":
            quorum = max(1, int(len(slots) * abort_quorum_frac))
            res = await _run_abort_round(client, base_urls, model_name, slots, quorum)
        elif policy == "partial":
            res = await _run_partial_round(client, base_urls, model_name, slots, chunk_tokens, on_version_bump)
        else:
            raise ValueError(f"Unknown policy: {policy!r}")
    return _format_policy_result(policy, res, time.perf_counter() - t0)


def _format_policy_result(policy: str, res: dict[str, Any], wall_s: float) -> dict[str, Any]:
    """Summarize wall time, useful throughput, aborts, and length distribution."""
    lens = [len(s.token_ids) for s in res["completed"]]
    tot_toks = sum(lens)
    return {
        "policy": policy, "wall_s": round(wall_s, 3), "completed_count": len(lens),
        "aborted_count": res["aborted"], "partial_resumes": res["resumes"],
        "total_tokens": tot_toks, "useful_tok_per_s": round(tot_toks / max(wall_s, 1e-6), 2),
        "mean_completed_len": round(tot_toks / max(len(lens), 1), 1),
        "completed_lengths": lens,
        "versions_seen": sorted({v for s in res["completed"] for v in s.token_versions}),
    }


async def _run_wait_round(
    client: httpx.AsyncClient, urls: list[str], model: str, slots: list[LivePartialSlot]
) -> dict[str, Any]:
    """Dispatch all N requests and stall until the slowest straggler finishes."""
    async def _one(slot: LivePartialSlot) -> LivePartialSlot:
        url = urls[slot.prompt_id % len(urls)]
        txt, ids, lps = await request_completion(client, url, model, slot.prompt_text, slot.target_tokens)
        slot.generated_text += txt
        slot.token_ids.extend(ids)
        slot.token_logprobs.extend(lps)
        slot.token_versions.extend([0] * len(ids))
        return slot

    done = list(await asyncio.gather(*[_one(s) for s in slots]))
    return {"completed": done, "aborted": 0, "resumes": 0}


async def _run_abort_round(
    client: httpx.AsyncClient, urls: list[str], model: str, slots: list[LivePartialSlot], quorum: int
) -> dict[str, Any]:
    """Cancel remaining in-flight stragglers as soon as quorum completions return."""
    async def _one(slot: LivePartialSlot) -> LivePartialSlot:
        url = urls[slot.prompt_id % len(urls)]
        txt, ids, lps = await request_completion(client, url, model, slot.prompt_text, slot.target_tokens)
        slot.generated_text += txt
        slot.token_ids.extend(ids)
        slot.token_logprobs.extend(lps)
        slot.token_versions.extend([0] * len(ids))
        return slot

    tasks = [asyncio.create_task(_one(s)) for s in slots]
    completed: list[LivePartialSlot] = []
    pending = set(tasks)
    while pending and len(completed) < quorum:
        done_now, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        for t in done_now:
            completed.append(t.result())
    for t in pending:
        t.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
    return {"completed": completed, "aborted": len(pending), "resumes": 0}


async def _run_partial_round(
    client: httpx.AsyncClient,
    urls: list[str],
    model: str,
    slots: list[LivePartialSlot],
    chunk_tokens: int,
    on_version_bump: Any,
) -> dict[str, Any]:
    """AReaL-style chunked partial rollouts pausing at weight version bumps."""
    active = list(slots)
    completed: list[LivePartialSlot] = []
    version, resumes = 0, 0
    cur_model = model
    while active:
        next_active: list[LivePartialSlot] = []
        chunk_res = await _step_partial_window(client, urls, cur_model, active, chunk_tokens, version)
        for slot in chunk_res:
            if slot.done:
                completed.append(slot)
            else:
                slot.resumes += 1
                resumes += 1
                next_active.append(slot)
        active = next_active
        if active:
            version += 1
            if on_version_bump is not None:
                cur_model = await on_version_bump(client, urls, version) or cur_model
    return {"completed": completed, "aborted": 0, "resumes": resumes}


async def _step_partial_window(
    client: httpx.AsyncClient,
    urls: list[str],
    model: str,
    active: list[LivePartialSlot],
    chunk_tokens: int,
    version: int,
) -> list[LivePartialSlot]:
    """Advance every active slot by up to chunk_tokens under current weight version."""
    async def _one(slot: LivePartialSlot) -> LivePartialSlot:
        url = urls[slot.prompt_id % len(urls)]
        step_n = min(chunk_tokens, slot.remaining)
        txt, ids, lps = await request_completion(client, url, model, slot.full_prompt(), step_n)
        slot.generated_text += txt
        slot.token_ids.extend(ids)
        slot.token_logprobs.extend(lps)
        slot.token_versions.extend([version] * len(ids))
        return slot

    return list(await asyncio.gather(*[_one(s) for s in active]))
