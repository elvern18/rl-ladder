"""Fig 1: Base Qwen3-1.7B RL loop + measured R0 -> R4b 4-bucket ladder on RTX 4070 SUPER."""

from __future__ import annotations

from common import (
    BLUE, BLUE_BG, GRAY, GRAY_BG, GREEN, GREEN_BG, MUTED, ORANGE, ORANGE_BG,
    RED, RED_BG, T_BLUE, T_GREEN, T_ORANGE, T_RED, T_VIOLET, VIOLET, VIOLET_BG,
    draw_header, draw_stacked_bar, new_fig, parts,
)

_RUNGS = [
    ("R0  HF eager + padded", 19.88, 73.69, 9.86, 0.00, "103.4 s  (1.00x)"),
    ("R1  vLLM L2 + Disk", 3.90, 14.47, 6.88, 37.38, "62.6 s  (1.65x)"),
    ("R2  + Pack + FP32 LP", 3.79, 14.05, 2.28, 76.96, "97.1 s  (Train 3.0x faster)"),
    ("R3  + GPU-Direct Sync", 3.78, 14.01, 1.63, 1.25, "20.7 s  (5.00x)"),
    ("R4a + Ada FP8 + LoRA", 3.17, 11.73, 1.34, 0.03, "16.3 s  (6.36x)"),
    ("R4b + FP8 KV + LoRA", 3.12, 11.55, 1.38, 0.04, "16.1 s  (6.43x)"),
]


_BASE_TOKS = [
    ("t_0", BLUE, "pos 0"), ("...", GRAY, ""), ("t_p", BLUE, "pos p"),
    ("o_1", GREEN, "p+1"), ("o_2", GREEN, "p+2"), ("...", GRAY, ""), ("o_T", GREEN, "p+T"),
]
_BASE_XS = [72, 132, 192, 266, 326, 386, 446]
_BASE_BOXES = [
    (564, 224, BLUE_BG, [("28 Qwen3 Blocks", 16, "#1e1e1e"), ("H = 2,048 | I = 6,144", 13, MUTED), ("hidden h_t -> BF16", 13, T_BLUE)]),
    (844, 214, ORANGE_BG, [("Tied LM Head", 16, "#1e1e1e"), ("logits z_t [151,936]", 13, MUTED), ("FP32: 1.24 GB / 2k seq", 13, T_RED)]),
    (1114, 262, GREEN_BG, [("Log-Prob + Verifier", 16, "#1e1e1e"), ("log pi(train) vs log pi(roll)", 13, MUTED), ("Countdown-4 < 0.1 ms", 13, T_GREEN)]),
]


def _draw_base_model(fig) -> None:
    parts.panel(
        fig, 44, 102, 1352, 232, "1. Base Model Loop (Generic Tokens, Qwen3-1.7B, 28 Layers)",
        fill=GRAY_BG, size=19, sub="Every RL systems optimization hooks into this forward + log-prob cycle",
    )
    for x, (lbl, fill, pos) in zip(_BASE_XS, _BASE_TOKS):
        parts.tile(fig, x, 208, lbl, fill=fill, size=44, w=54, font=16, pos=pos)
    fig.text(160, 196, "Prompt (mask = 0)", size=14, color=T_BLUE, anchor="middle")
    fig.text(386, 196, "Rollout tokens (mask = 1)", size=14, color=T_GREEN, anchor="middle")
    for ax0, ax1 in [(512, 556), (794, 836), (1064, 1106)]:
        fig.arrow([(ax0, 230), (ax1, 230)], sw=2.0)
    for bx, bw, fill, lines in _BASE_BOXES:
        parts.box(fig, bx, 188, bw, 86, lines, fill=fill)
    fig.text(72, 316, "Qwen3-1.7B: 1.72B params | BF16 weights 3.21 GiB | KV 112 KiB/tok | LoRA r=16 (7 linears) = 17.43M (33.3 MiB)", size=14, color=MUTED)


def _draw_ladder_bars(fig) -> None:
    parts.panel(
        fig, 44, 354, 1352, 412, "2. Measured 4-Bucket Step Time on RTX 4070 SUPER (Bimodal: 9 x 256 + 1 x 2,048 tok, 3-Seed Median)",
        fill="#ffffff", size=19, sub="Each rung kills the biggest exposed bucket until only the 71.8% synchronous straggler bubble remains",
    )
    bar_x, max_w, scale = 330, 820, 105.0
    for idx, (label, roll, bub, tr, sync, note) in enumerate(_RUNGS):
        y = 438 + idx * 50
        fig.text(68, y + 20, label, size=15, color="#1e1e1e")
        segs = [(roll, BLUE, T_BLUE), (bub, RED, T_RED), (tr, ORANGE, T_ORANGE), (sync, VIOLET, T_VIOLET)]
        draw_stacked_bar(fig, bar_x, y, max_w, 30, segs, scale)
        end_x = bar_x + max_w * ((roll + bub + tr + sync) / scale)
        fig.text(end_x + 14, y + 20, note, size=14, color="#1e1e1e")


def _draw_takeaways(fig) -> None:
    parts.panel(fig, 44, 780, 1352, 160, "3. Why Each Bottleneck Moves (Measured Story)", fill=GREEN_BG, size=18)
    cols = [
        (68, "R0 -> R1 (Rollout)", ["vLLM cuts rollout 5.09x", "93.6 s -> 18.4 s (237 tok/s)", "Exposes 59.7% Disk sync!"]),
        (404, "R1 -> R2 (Train)", ["1D Pack + 256-tok FP32 LP", "Pad waste: 77.3% -> 0.0%", "Train: 6.88 s -> 2.28 s (3x)"]),
        (740, "R2 -> R3 (Weight Sync)", ["GPU-Direct: 119 ms (26.9 GB/s)", "LoRA hot-swap: 37 ms (33 MiB)", "Step: 97.1 s -> 20.7 s (5.0x)"]),
        (1076, "R3 -> R4b (Ada FP8)", ["FP8+KV: 297 tok/s (+21.3%)", "Step: 16.1 s (6.43x vs R0)", "71.8% Bubble -> needs R6!"]),
    ]
    for x, head, lines in cols:
        fig.text(x, 846, head, size=15, color=T_GREEN)
        parts.text_lines(fig, x, 872, lines, size=13, gap=20, color=MUTED)


def build():
    fig = new_fig("01-base-rl-loop-and-ladder", seed=11)
    draw_header(
        fig, "rl-ladder: 6.43x Faster on One RTX 4070 SUPER",
        "Measured 4-bucket GPU utilization on Qwen/Qwen3-1.7B (R0 through R4b, USD 0 local climb)",
        [(BLUE, "Rollout"), (RED, "Bubble"), (ORANGE, "Train"), (VIOLET, "Sync")],
    )
    _draw_base_model(fig)
    _draw_ladder_bars(fig)
    _draw_takeaways(fig)
    return fig
