"""Unit tests for pure-PyTorch LoRALinear (LoRA Without Regret)."""

from pathlib import Path

import json
import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from rl_ladder.model.lora import (
    LoRALinear,
    count_trainable_params,
    export_lora_adapter,
    inject_lora,
    load_lora_state_dict,
    lora_state_dict,
    merge_all,
    unmerge_all,
)


def _tiny_qwen3() -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    return Qwen3ForCausalLM(cfg).eval()


def test_lora_linear_zero_init_and_merge_parity() -> None:
    torch.manual_seed(0)
    base = nn.Linear(16, 12, bias=True)
    x = torch.randn(3, 16)
    expected_base = base(x).clone()
    lora = LoRALinear(base, rank=4, alpha=8.0)
    assert torch.allclose(lora(x), expected_base, atol=1e-6)
    with torch.no_grad():
        lora.lora_b.normal_(0.0, 0.2)
    unmerged = lora(x)
    manual = expected_base + (x @ lora.lora_a.T @ lora.lora_b.T) * (8.0 / 4)
    assert torch.allclose(unmerged, manual, atol=1e-5)
    lora.merge()
    lora.merge()  # idempotent
    assert torch.allclose(lora(x), unmerged, atol=1e-5)
    lora.unmerge()
    lora.unmerge()  # idempotent
    assert torch.allclose(lora(x), unmerged, atol=1e-5)


def test_inject_lora_all_seven_linears_and_export(tmp_path: Path) -> None:
    torch.manual_seed(1)
    model = _tiny_qwen3()
    replaced = inject_lora(model, rank=4, alpha=8.0)
    assert len(replaced) == 2 * 7
    trainable, total = count_trainable_params(model)
    assert 0 < trainable < total
    for name, p in model.named_parameters():
        assert p.requires_grad == ("lora_a" in name or "lora_b" in name)
    for m in model.modules():
        if isinstance(m, LoRALinear):
            nn.init.normal_(m.lora_b, 0.0, 0.05)
    state = lora_state_dict(model)
    assert len(state) == 2 * 7 * 2
    x = torch.randint(0, 256, (1, 8))
    y_unmerged = model(x).logits.detach()
    merge_all(model)
    y_merged = model(x).logits.detach()
    assert torch.allclose(y_unmerged, y_merged, atol=1e-4)
    unmerge_all(model)
    export_dir = export_lora_adapter(model, tmp_path / "adapter", rank=4, alpha=8.0)
    saved = load_file(str(export_dir / "adapter_model.safetensors"))
    cfg = json.loads((export_dir / "adapter_config.json").read_text())
    assert len(saved) == 2 * 7 * 2
    assert cfg["r"] == 4 and cfg["lora_alpha"] == 8.0
    assert load_lora_state_dict(model, state) == 2 * 7 * 2
