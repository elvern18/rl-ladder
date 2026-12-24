"""Fig 4: R4/R5 Train-Inference Mismatch Forensics (Precision Matrix + 5-Way Loss Suite)."""

from __future__ import annotations

from common import (
    BLUE, BLUE_BG, GRAY_BG, GREEN, GREEN_BG, MUTED, ORANGE, ORANGE_BG,
    RED, RED_BG, T_BLUE, T_GREEN, T_ORANGE, T_RED, T_VIOLET, VIOLET, VIOLET_BG,
    draw_header, draw_step, new_fig, parts,
)


def _draw_precision_ladder(fig) -> None:
    parts.panel(
        fig, 44, 102, 740, 392, "1. Controlled Precision Matrix (16 Identical Prompts, Qwen3-1.7B)",
        fill="#ffffff", size=18, sub="Same weights, T=1.0, batch=16: numeric engine mismatch before any step",
    )
    rows = [
        ("FP16 / FP16", 0.03, GREEN, "0.0016 | KL 1.8e-5 | clip 0.0% | 1,466 tok/s"),
        ("BF16 / BF16", 0.16, BLUE, "0.0111 | KL 7.4e-4 | clip 0.7% | 1,524 tok/s"),
        ("FP8  / BF16", 0.70, ORANGE, "0.0614 | KL 0.122  | max rho 50.8 | 2,038 tok/s"),
        ("FP8+KV/BF16", 0.96, RED, "0.0864 | KL 0.732  | clip 4.1% | 1,975 tok/s"),
    ]
    fig.text(68, 198, "Rollout/Train", size=13, color=MUTED)
    fig.text(215, 198, "Mean |log pi(train) - log pi(roll)| (bar) + Measured Metrics", size=13, color=MUTED)
    for i, (lbl, frac, fill, note) in enumerate(rows):
        y = 216 + i * 50
        fig.text(68, y + 16, lbl, size=14, color="#1e1e1e")
        parts.hbar(fig, 215, y, 220, frac, h=22, fill=fill)
        fig.text(448, y + 16, note, size=12, color=MUTED)
    parts.box(
        fig, 68, 426, 692, 54,
        [("FP16 (10-bit mantissa) is 6.8x tighter than BF16 (7-bit) and 53x tighter than FP8+KV!", 13, T_GREEN),
         ("FP8 +34% decode speed buys real throughput, but triggers 50x ratio spikes on tail tokens.", 12, MUTED)],
        fill=GRAY_BG,
    )


def _draw_fork_token(fig) -> None:
    parts.panel(
        fig, 804, 102, 592, 392, "2. Fork-Token Test (rho = 3.0, A = +1.0)",
        fill=ORANGE_BG, size=18, sub="Why loss design changes what survives mismatch",
    )
    items = [
        (190, "GRPO (clip +/-0.2): grad = 0.00", "min(3.0*A, 1.2*A) hits flat clip -> drops fork token!", RED_BG, T_RED),
        (262, "TIS (cap C=2.0): grad = -2.00", "stop-grad(min(rho, 2.0)) * A * log pi -> bounded!", BLUE_BG, T_BLUE),
        (334, "CISPO (clip +/-0.2): grad = -1.20", "stop-grad(clip(rho, 0.8, 1.2)) * A * log pi -> smooth!", VIOLET_BG, T_VIOLET),
        (406, "GSPO (seq geometric mean): smooth", "s = exp(mean log rho) averages single-tok FP8 jitter!", GREEN_BG, T_GREEN),
    ]
    for y, head, sub, fill, col in items:
        parts.box(fig, 828, y, 544, 60, [(head, 14, col), (sub, 12, MUTED)], fill=fill)


_R5_CARDS = [
    (66, 1, "GRPO FP8 (raw)", RED_BG, ["|d log p|: 0.0657", "k3 KL: 3,777 (spike!)", "Exact: 1.04%", "Late rew: 0.0703", "Grad norm: 1.042", "0.72 s/step"]),
    (332, 2, "FP32 + TIS (FP8)", BLUE_BG, ["|d log p|: 0.0581", "Clip frac: 0.35%", "Exact: 9.38% (9x!)", "Late rew: 0.0953", "Grad norm: 0.229", "93.8% format"]),
    (598, 3, "FP32 + CISPO", VIOLET_BG, ["|d log p|: 0.0488", "k3 KL: 0.558 (6768x!)", "Exact: 2.08%", "Grad norm: 0.038", "Very conservative", "on tiny 12-step run"]),
    (864, 4, "FP32 + GSPO", GREEN_BG, ["|d log p|: 0.0758", "k3 KL: 74.3 (51x!)", "Exact: 6.25% (6x!)", "Late rew: 0.1141 (#1 FP8)", "Final fmt: 100.0%", "1.85 s/step"]),
    (1130, 5, "FP16 Control", GREEN_BG, ["|d log p|: 0.00112 (59x!)", "k3 KL: 1.7e-5 | 0% clip", "Exact: 6.77% (6.5x!)", "Late rew: 0.1281 (#1!)", "Final fmt: 100.0%", "2.62 s/step"]),
]


def _draw_r5_results(fig) -> None:
    parts.panel(
        fig, 44, 514, 1352, 422, "3. R5 Live 5-Way Forensics on 12-Step Countdown-4 (Qwen3-1.7B LoRA, RTX 4070 SUPER)",
        fill="#ffffff", size=19, sub="All 5 arms share identical seed=0, prompts, and lr=1e-4 (zero NaNs after FP32 master LoRA fix)",
    )
    for x, n, title, fill, lines in _R5_CARDS:
        draw_step(fig, x, 608, 246, 212, n, title, lines, fill=fill, size=13, gap=22)
    parts.box(
        fig, 66, 840, 1308, 76,
        [("Real Bug Caught Live in R5 (FP16 Mixed-Precision Lesson):", 14, T_ORANGE),
         ("Pure float16 LoRA parameters caused AdamW eps=1e-8 to underflow to 0.0 -> 0/0 = NaN on Step 1! Keeping FP32 master LoRA", 13, MUTED),
         ("weights while running FP16 forward + FP16 vLLM fixed NaNs completely and delivered 59x tighter mismatch and #1 reward.", 13, T_GREEN)],
        fill=ORANGE_BG,
    )


def build():
    fig = new_fig("04-mismatch-forensics", seed=44)
    draw_header(
        fig, "R4 + R5: Train-Inference Mismatch Forensics",
        "Measured precision escalation (FP16 -> BF16 -> FP8 -> FP8+KV) and 5-way stabilization on RTX 4070 SUPER",
        [(GREEN, "FP16 / GSPO"), (BLUE, "BF16 / TIS"), (ORANGE, "FP8"), (RED, "Mismatch")],
    )
    _draw_precision_ladder(fig)
    _draw_fork_token(fig)
    _draw_r5_results(fig)
    return fig
