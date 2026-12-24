"""CPU unit tests for HFRolloutEngine and RLTrainer (padded vs packed parity)."""

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from rl_ladder.config import RLConfig
from rl_ladder.rollout.hf_rollout import HFRolloutEngine
from rl_ladder.trainer.loop import RLTrainer


class _StubTokenizer:
    """Minimal deterministic tokenizer for fast offline CPU trainer tests."""

    pad_token_id = 0
    eos_token_id = 1
    padding_side = "right"
    chat_template = None

    def __call__(self, texts: list[str], return_tensors: str = "pt", padding: bool = True):
        del return_tensors, padding
        rows = [[2 + (ord(c) % 60) for c in t[:6]] for t in texts]
        width = max(len(r) for r in rows)
        ids, mask = [], []
        for r in rows:
            pad = width - len(r)
            if self.padding_side == "left":
                ids.append([0] * pad + r)
                mask.append([0] * pad + [1] * len(r))
            else:
                ids.append(r + [0] * pad)
                mask.append([1] * len(r) + [0] * pad)
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return " ".join(str(t) for t in token_ids)


def _tiny_qwen3() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    return Qwen3ForCausalLM(cfg)


def test_hf_rollout_exact_logprobs_and_padded_vs_packed_trainer_step() -> None:
    tok = _StubTokenizer()
    model_a = _tiny_qwen3()
    model_b = _tiny_qwen3()
    model_b.load_state_dict(model_a.state_dict())

    cfg_pad = RLConfig.for_rung("R0", lora_enabled=True, lora_rank=4, lora_alpha=8.0, group_size=2, train_dtype="bf16")
    cfg_pack = cfg_pad.with_overrides(pack_sequences=True, chunked_logprob_size=4, fp32_lm_head=False)

    torch.manual_seed(11)
    tr_pad = RLTrainer(cfg_pad, model=model_a, tokenizer=tok, device="cpu", grad_checkpointing=False)
    torch.manual_seed(11)
    tr_pack = RLTrainer(cfg_pack, model=model_b, tokenizer=tok, device="cpu", grad_checkpointing=False)

    torch.manual_seed(7)
    rollout = HFRolloutEngine(tr_pad.model, tok)
    batch = rollout.generate(["alpha", "beta-long"], max_new_tokens=6, temperature=1.0, exact_lengths=[4, 6])
    assert [t.response_len for t in batch.trajectories] == [4, 6]

    res_pad = tr_pad.train_step(batch.trajectories, rewards=[1.0, 0.0], micro_batch_size=2)
    res_pack = tr_pack.train_step(batch.trajectories, rewards=[1.0, 0.0])

    # Both trainers evaluate the EXACT same weights that generated the rollout -> ~0 mismatch!
    assert res_pad.mean_abs_logp_diff < 5e-2
    assert res_pack.mean_abs_logp_diff < 5e-2
    assert res_pad.pad_waste_frac > 0.0
    assert res_pack.pad_waste_frac == 0.0
    assert abs(res_pad.loss - res_pack.loss) < 5e-2
