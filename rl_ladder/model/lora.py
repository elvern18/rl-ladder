"""Pure-PyTorch LoRALinear implementing LoRA Without Regret (no PEFT).

Applies low-rank adapters to all 7 linear layers per block (q/k/v/o + MLP
gate/up/down) with exact alpha/r scaling so optimal LR stays rank-invariant.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from rl_ladder.config import ALL_SEVEN_LINEARS


class LoRALinear(nn.Module):
    """Frozen nn.Linear augmented with trainable low-rank factors B @ A."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be > 0, got {rank}")
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank
        self.merged = False
        param_dtype = torch.float32 if base.weight.dtype == torch.float16 else base.weight.dtype
        factory = {"device": base.weight.device, "dtype": param_dtype}
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, **factory))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, **factory))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def delta_weight(self) -> torch.Tensor:
        """Compute low-rank update matrix (alpha / r) * (B @ A)."""
        return (self.lora_b @ self.lora_a) * self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply base linear plus scaled low-rank branch unless merged."""
        out = self.base(x)
        if self.merged:
            return out
        a = self.lora_a.to(x.dtype)
        b = self.lora_b.to(x.dtype)
        low_rank = F.linear(F.linear(x, a), b)
        return out + low_rank * self.scale

    @torch.no_grad()
    def merge(self) -> None:
        """Fold adapter delta into base weight in-place (idempotent)."""
        if self.merged:
            return
        self.base.weight.add_(self.delta_weight().to(self.base.weight.dtype))
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        """Subtract folded adapter delta from base weight (idempotent)."""
        if not self.merged:
            return
        self.base.weight.sub_(self.delta_weight().to(self.base.weight.dtype))
        self.merged = False


def inject_lora(
    model: nn.Module,
    rank: int = 16,
    alpha: float = 32.0,
    targets: tuple[str, ...] = ALL_SEVEN_LINEARS,
) -> list[str]:
    """Freeze base model and wrap matching nn.Linear leaves with LoRALinear."""
    for param in model.parameters():
        param.requires_grad_(False)
    replaced: list[str] = []
    target_set = set(targets)
    for name, module in list(model.named_modules()):
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in target_set or not isinstance(module, nn.Linear):
            continue
        _replace_submodule(model, name, LoRALinear(module, rank, alpha))
        replaced.append(name)
    return replaced


def _replace_submodule(root: nn.Module, path: str, replacement: nn.Module) -> None:
    """Replace a dotted submodule path on root in-place."""
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], replacement)


def iter_lora_modules(model: nn.Module) -> list[tuple[str, LoRALinear]]:
    """Return all (name, LoRALinear) pairs in deterministic order."""
    return [(n, m) for n, m in model.named_modules() if isinstance(m, LoRALinear)]


def merge_all(model: nn.Module) -> None:
    """Merge every LoRALinear adapter into its base weight."""
    for _, module in iter_lora_modules(model):
        module.merge()


def unmerge_all(model: nn.Module) -> None:
    """Unmerge every LoRALinear adapter from its base weight."""
    for _, module in iter_lora_modules(model):
        module.unmerge()


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract only trainable LoRA A/B tensors (detached)."""
    state: dict[str, torch.Tensor] = {}
    for name, module in iter_lora_modules(model):
        state[f"{name}.lora_a"] = module.lora_a.detach()
        state[f"{name}.lora_b"] = module.lora_b.detach()
    return state


@torch.no_grad()
def load_lora_state_dict(
    model: nn.Module, state: dict[str, torch.Tensor]
) -> int:
    """Load LoRA A/B tensors into matching modules; returns loaded tensor count."""
    loaded = 0
    for name, module in iter_lora_modules(model):
        key_a, key_b = f"{name}.lora_a", f"{name}.lora_b"
        if key_a in state:
            module.lora_a.copy_(state[key_a].to(module.lora_a.device, module.lora_a.dtype))
            loaded += 1
        if key_b in state:
            module.lora_b.copy_(state[key_b].to(module.lora_b.device, module.lora_b.dtype))
            loaded += 1
    return loaded


def export_lora_adapter(
    model: nn.Module,
    out_dir: str | Path,
    rank: int,
    alpha: float,
    targets: tuple[str, ...] = ALL_SEVEN_LINEARS,
) -> Path:
    """Write vLLM-compatible adapter_model.safetensors + adapter_config.json."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for name, module in iter_lora_modules(model):
        prefix = f"base_model.model.{name}"
        dtype = module.base.weight.dtype
        tensors[f"{prefix}.lora_A.weight"] = module.lora_a.detach().to("cpu", dtype).contiguous()
        tensors[f"{prefix}.lora_B.weight"] = module.lora_b.detach().to("cpu", dtype).contiguous()
    save_file(tensors, str(dest / "adapter_model.safetensors"))
    config = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "target_modules": list(targets),
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    (dest / "adapter_config.json").write_text(json.dumps(config, indent=2))
    return dest


def count_trainable_params(model: nn.Module) -> tuple[int, int]:
    """Return (trainable_params, total_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total
