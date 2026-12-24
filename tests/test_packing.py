"""Unit tests for 1D sequence packing, O(S) packed SDPA, and chunked FP32 log-probs."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.masking_utils import create_causal_mask

from rl_ladder.trainer.packing import (
    chunked_logprobs,
    pack_sequences,
    use_packed_sdpa,
)


def _tiny_qwen3() -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    return Qwen3ForCausalLM(cfg).eval()


def test_pack_sequences_boundaries_and_response_mask() -> None:
    seqs = [[10, 11, 12, 13], [20, 21, 22]]
    batch = pack_sequences(seqs, prompt_lens=[2, 1])
    assert batch.cu_seqlens == (0, 4, 7)
    assert batch.position_ids.tolist() == [[0, 1, 2, 3, 0, 1, 2]]
    assert batch.target_ids.tolist() == [11, 12, 13, 0, 21, 22, 0]
    # Seq 0 (len 4, prompt 2): predict positions 1->12 and 2->13 (pos 3 is boundary False)
    # Seq 1 (len 3, prompt 1): predict positions 0->21 and 1->22 (pos 2 is boundary False)
    assert batch.response_mask.tolist() == [False, True, True, False, True, True, False]
    assert batch.seq_ids.tolist() == [0, 0, 0, 0, 1, 1, 1]


def test_packed_sdpa_matches_individual_forwards_with_zero_4d_mask() -> None:
    torch.manual_seed(42)
    model = _tiny_qwen3()
    seqs = [
        torch.randint(1, 127, (7,)).tolist(),
        torch.randint(1, 127, (13,)).tolist(),
        torch.randint(1, 127, (5,)).tolist(),
    ]
    batch = pack_sequences(seqs, prompt_lens=[3, 4, 2])
    ref_hiddens = []
    with torch.no_grad():
        for seq in seqs:
            ids = torch.tensor([seq], dtype=torch.long)
            ref_hiddens.append(model.model(input_ids=ids).last_hidden_state.squeeze(0))
        ref_cat = torch.cat(ref_hiddens, dim=0)
        with use_packed_sdpa(model):
            mask = create_causal_mask(
                config=model.config,
                inputs_embeds=torch.zeros(1, 25, 32),
                attention_mask=None,
                past_key_values=None,
                position_ids=batch.position_ids,
            )
            assert mask is None, "Must never materialize O(S^2) 4D mask!"
            packed_out = model.model(
                input_ids=batch.input_ids,
                position_ids=batch.position_ids,
                cu_seqlens=batch.cu_seqlens,
            ).last_hidden_state.squeeze(0)
    max_diff = (packed_out - ref_cat).abs().max().item()
    assert max_diff < 1e-5, f"Packed vs individual diff too large: {max_diff}"


def test_chunked_logprobs_forward_and_backward_exactness() -> None:
    torch.manual_seed(7)
    h1 = torch.randn(19, 32, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    head1 = nn.Linear(32, 128, bias=False)
    head2 = nn.Linear(32, 128, bias=False)
    head2.weight.data.copy_(head1.weight.data)
    targets = torch.randint(0, 128, (19,))
    ref_lp = F.log_softmax(head1(h1).float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    chunk_lp = chunked_logprobs(h2, head2, targets, chunk_size=5, fp32_lm_head=True)
    assert torch.allclose(chunk_lp, ref_lp, atol=1e-5)
    ref_lp.sum().backward()
    chunk_lp.sum().backward()
    assert torch.allclose(h2.grad, h1.grad, atol=1e-5)
    assert torch.allclose(head2.weight.grad, head1.weight.grad, atol=1e-5)


def test_packed_sdpa_backward_with_gradient_checkpointing() -> None:
    torch.manual_seed(3)
    model = _tiny_qwen3().train()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    batch = pack_sequences([[2, 3, 4, 5], [6, 7, 8, 9, 10]], prompt_lens=[2, 2])
    with use_packed_sdpa(model):
        hidden = model.model(
            input_ids=batch.input_ids,
            position_ids=batch.position_ids,
            cu_seqlens=batch.cu_seqlens,
            use_cache=False,
        ).last_hidden_state.squeeze(0)
        lp = chunked_logprobs(hidden[batch.response_mask], model.lm_head, batch.target_ids[batch.response_mask], chunk_size=3)
        (-lp.mean()).backward()
    assert model.lm_head.weight.grad is not None and torch.isfinite(model.lm_head.weight.grad).all()
