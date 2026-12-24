"""Unit tests for RLConfig presets and overrides."""

import pytest

from rl_ladder.config import ALL_SEVEN_LINEARS, RLConfig


def test_presets_cover_all_eight_rungs() -> None:
    for idx in range(8):
        cfg = RLConfig.for_rung(f"R{idx}")
        assert cfg.rung == f"R{idx}"
        assert cfg.lora_targets == ALL_SEVEN_LINEARS


def test_overrides_and_serialization() -> None:
    cfg = RLConfig.for_rung("R4", seed=2, group_size=8)
    assert cfg.rollout_dtype == "fp8"
    assert cfg.seed == 2
    assert cfg.group_size == 8
    data = cfg.to_dict()
    assert data["rung"] == "R4"
    assert isinstance(data["lora_targets"], list)


def test_unknown_rung_raises() -> None:
    with pytest.raises(ValueError, match="Unknown rung"):
        RLConfig.for_rung("R99")
