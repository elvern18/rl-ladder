"""Shared weight-sync types and clean HF-named merged weight iterator."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import save_file

from rl_ladder.model.lora import LoRALinear


@dataclass(frozen=True)
class SyncMetrics:
    """Timing and wire-byte telemetry for one trainer -> rollout weight sync."""

    method: str
    wall_s: float
    payload_bytes: int
    details: dict[str, Any]

    @property
    def payload_mib(self) -> float:
        return self.payload_bytes / (1024**2)

    @property
    def effective_gb_per_s(self) -> float:
        return 0.0 if self.wall_s <= 0 else (self.payload_bytes / 1e9) / self.wall_s


@torch.no_grad()
def iter_hf_weights(model: nn.Module) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield clean Hugging Face (name, tensor) pairs with LoRA deltas folded on the fly.

    Avoids mutating base weights permanently and skips raw lora_a/lora_b keys.
    """
    lora_map = {name: mod for name, mod in model.named_modules() if isinstance(mod, LoRALinear)}
    yielded: set[str] = set()
    for name, mod in lora_map.items():
        w = mod.base.weight.detach()
        merged = w if mod.merged else (w + mod.delta_weight().to(w.dtype))
        yield f"{name}.weight", merged.contiguous()
        yielded.add(f"{name}.base.weight")
        yielded.add(f"{name}.lora_a")
        yielded.add(f"{name}.lora_b")
        if mod.base.bias is not None:
            yield f"{name}.bias", mod.base.bias.detach().contiguous()
            yielded.add(f"{name}.base.bias")
    for name, param in model.named_parameters():
        if name in yielded:
            continue
        yield name, param.detach().contiguous()


def save_hf_weights_dir(model: nn.Module, out_dir: str | Path) -> tuple[Path, int]:
    """Save clean HF-named safetensors checkpoint (plus config.json) for vLLM reload."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    nbytes = 0
    for name, tensor in iter_hf_weights(model):
        cpu_t = tensor.cpu().contiguous()
        tensors[name] = cpu_t
        nbytes += cpu_t.numel() * cpu_t.element_size()
    save_file(tensors, str(dest / "model.safetensors"))
    if hasattr(model, "config"):
        model.config.save_pretrained(str(dest))
    return dest, nbytes
