"""Fig 2: Under the hood of R1 (vLLM sleep L2) and R2 (1D Packing + Chunked FP32 + LoRA)."""

from __future__ import annotations

from common import (
    BLUE, BLUE_BG, GREEN, GREEN_BG, MUTED, ORANGE, ORANGE_BG,
    RED, RED_BG, T_BLUE, T_GREEN, T_ORANGE, T_RED, VIOLET_BG,
    draw_header, draw_step, new_fig, parts,
)


_SLEEP_STEPS = [
    (68, 300, 1, "Awake (6.1 - 7.8 GiB)", "#ffffff", ["CUDA Graphs captured once", "Weights + KV live at virtual", "addresses V_w and V_{kv}.", "Qwen3-1.7B: 237 tok/s"]),
    (422, 306, 2, "sleep(L2) [75-120 ms]", GREEN_BG, ["cuMemUnmap frees physical", "VRAM (-6.06 GiB!) while", "V_w & V_{kv} stay pinned.", "L1 CPU offload: 2,493 ms!"]),
    (782, 278, 3, "Trainer Runs on GPU", ORANGE_BG, ["Free VRAM jumps to ~10.5 GiB", "PyTorch LoRA backward +", "AdamW runs without OOM.", "Zero vLLM teardown!"]),
    (1114, 260, 4, "Wake Up [147 ms]", VIOLET_BG, ["wake weights: 47-99 ms", "Push updated theta_{k+1}", "wake KV cache: 60-100 ms", "Graphs replay immediately!"]),
]
_LORA_BOXES = [
    (486, 130, "#ffffff", [("3 Rules for Zero-Regret RL Parity", 15, "#1e1e1e"), ("1. All 7 linears/block: q/k/v/o + gate/up/down", 13, MUTED), ("2. Exact (alpha / r) scaling (r=16, alpha=32)", 13, MUTED), ("3. ~10x FullFT LR (1e-4 vs 1e-5) + FP32 master", 13, MUTED), ("   when base is FP16 (prevents AdamW eps NaN)", 13, T_ORANGE)]),
    (636, 144, GREEN_BG, [("Qwen3-0.6B Parity (12-Step Countdown-4)", 15, "#1e1e1e"), ("FullFT (lr=1e-5, 596M): 6,738 MiB | 0.568 s/step", 13, MUTED), ("   early->late rew: 0.0609 -> 0.0922 | KL 0.00105", 13, MUTED), ("LoRA r=16 (lr=1e-4, 10.1M = 1.69%): 2,660 MiB", 13, T_GREEN), ("   early->late rew: 0.0703 -> 0.0922 | KL 0.00091", 13, T_GREEN)]),
    (800, 116, "#ffffff", [("Qwen3-1.7B Footprint Unlocked on 4070", 15, T_BLUE), ("FullFT AdamW: 25.64 GiB (OOM on 12 GB 4070!)", 13, T_RED), ("LoRA r=16 static: 3.47 GiB (7.4x smaller!)", 13, T_GREEN), ("Adapter wire size: 33.3 MiB (98.6x smaller!)", 13, T_BLUE)]),
]


def _draw_sleep_panel(fig) -> None:
    parts.panel(
        fig, 44, 102, 1352, 282, "1. R1 Colocated Sleep/Wake: CuMemAllocator Virtual-Address Pinning",
        fill=BLUE_BG, size=19, sub="RTX 4070 SUPER (WSL2 CUDA 13.0): Level 2 is 20.8x faster than Level 1",
    )
    for x, w, n, title, fill, lines in _SLEEP_STEPS:
        draw_step(fig, x, 200, w, 166, n, title, lines, fill=fill)
    for ax0, ax1 in [(374, 414), (734, 774), (1066, 1106)]:
        fig.arrow([(ax0, 283), (ax1, 283)], sw=2.0)


def _draw_packing_panel(fig) -> None:
    parts.panel(
        fig, 44, 400, 838, 536, "2. R2 Zero-Padding 1D Packing + O(S) SDPA + 256-Tok Chunked FP32 Logits",
        fill="#ffffff", size=19, sub="Fixes transformers 5.x O(S^2) 4D mask trap and breaks the 6.42 GB FP32 logits wall",
    )
    parts.box(
        fig, 68, 486, 790, 108,
        [("R1 Padded Batch: 10 seqs padded to 2,095 = 20,950 tokens (77.3% PAD WASTE!)", 15, T_RED),
         ("seq 0..8: [ 256 real tok | 1,839 PAD ]   seq 9: [ 2,095 real tok ]", 13, MUTED),
         ("Unchunked FP32 logits [1, 2095, 151936] -> 1.28 GB/seq | Train = 6.88 s, 8,677 MiB peak", 13, MUTED)],
        fill=RED_BG,
    )
    fig.arrow([(463, 600), (463, 632)], sw=2.2)
    parts.box(
        fig, 68, 638, 790, 126,
        [("R2 1D Packed Stream: 4,760 real tokens, 0.0% PAD (offsets = [0, L_0, L_0+L_1, ...])", 15, T_GREEN),
         ("1. Custom mask registry -> returns None in O(1) (blocks [1, 1, S, S] 4D mask!)", 13, MUTED),
         ("2. Custom SDPA registry -> slices Q/K/V per [s:e] -> fused causal SDPA (0 cross-seq leak)", 13, MUTED),
         ("3. Positions reset 0..L_i-1 per sequence; response mask = False at every boundary", 13, MUTED)],
        fill=GREEN_BG,
    )
    fig.arrow([(463, 770), (463, 800)], sw=2.2)
    parts.box(
        fig, 68, 806, 790, 110,
        [("256-Token Chunked FP32 LM Head -> Peak Logits Capped at 155.6 MB (not 6.42 GB!)", 15, T_BLUE),
         ("Active hidden states sliced in chunks of 256 -> FP32 linear -> log-softmax -> gather(y_t)", 13, MUTED),
         ("Measured R1 -> R2: Train 6.88 s -> 2.28 s (3.02x faster!), k3 KL tightened 0.00111 -> 0.00088", 13, T_GREEN)],
        fill=BLUE_BG,
    )


def _draw_lora_panel(fig) -> None:
    parts.panel(
        fig, 902, 400, 494, 536, "3. LoRA Without Regret (Measured)",
        fill=ORANGE_BG, size=19, sub="Pure-PyTorch 50-line LoRALinear (no PEFT)",
    )
    for y, h, fill, lines in _LORA_BOXES:
        parts.box(fig, 926, y, 446, h, lines, fill=fill)


def build():
    fig = new_fig("02-sleep-l2-and-packing", seed=22)
    draw_header(
        fig, "R1 + R2: Sleep(L2), 1D Packing, and LoRA",
        "How one 12 GB RTX 4070 SUPER runs colocated vLLM + Qwen3-1.7B training at 0% pad waste",
        [(BLUE, "vLLM / Logits"), (GREEN, "Packed / LoRA"), (ORANGE, "Trainer"), (RED, "Pad Trap")],
    )
    _draw_sleep_panel(fig)
    _draw_packing_panel(fig)
    _draw_lora_panel(fig)
    return fig
