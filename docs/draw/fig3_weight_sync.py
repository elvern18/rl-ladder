"""Fig 3: R3 4-Way Weight Sync Spectrum (Disk vs GPU-Direct vs LoRA vs Baseten XOR+zstd)."""

from __future__ import annotations

from common import (
    BLUE, BLUE_BG, GREEN, GREEN_BG, MUTED, RED, RED_BG,
    T_BLUE, T_GREEN, T_ORANGE, T_RED, T_VIOLET, VIOLET, VIOLET_BG,
    draw_header, draw_step, new_fig, parts,
)


_SYNC_CARDS = [
    (68, 1, "Disk Safetensors (R1)", RED_BG, ["Payload: 3,281.7 MiB (1.7B)", "Write ext4 + reload weights", "Measured: 43.8 - 141.8 s", "Eff. BW: 0.02 - 0.07 GB/s", "WSL2 dirty-page flush cliff!", "Verdict: baseline wall (1x)"]),
    (404, 2, "GPU-Direct / IPC (R3)", BLUE_BG, ["Payload: 3,281.7 MiB (1.7B)", "wake weights -> stream GPU", "Measured: 119.3 ms (26.9 GB/s)", "0 extra GiB, 0 CPU copy!", "WSL2 blocks cuIpcOpen (err400)", "Verdict: 367-1,189x faster!"]),
    (740, 3, "LoRA Hot-Swap (R3+)", GREEN_BG, ["Payload: 33.3 MiB (98.6x less)", "Export only A,B safetensors", "Measured: 37.1 ms export", "~110 ms incl. 1st-gen load", "0.88% of Countdown-4 step!", "Verdict: 400-1,200x faster!"]),
    (1076, 4, "Baseten XOR + zstd (R3)", VIOLET_BG, ["Qwen3-0.6B FullFT (1,137 MiB)", "zstd(bytes(k) XOR bytes(k+1))", "lr=1e-6: 99.394% same bytes!", "Wire: 18.51 MiB (1.628% BW!)", "bit-exact = True (311 tensors)", "Verdict: 61.4x less WAN BW!"]),
]
_LAT_BARS = [("Disk (43,784 ms)", 0.96, RED), ("GPU-Direct (119 ms)", 0.16, BLUE), ("LoRA Export (37 ms)", 0.07, GREEN)]


def _draw_four_paths(fig) -> None:
    parts.panel(
        fig, 44, 102, 1352, 438, "1. Four Ways to Push Updated Weights theta_{k+1} from Trainer -> Rollout (RTX 4070 SUPER)",
        fill="#ffffff", size=19, sub="R1 Disk sync burned 59.7-79.3% of step time; R3 cuts sync up to 1,000x",
    )
    for x, n, title, fill, lines in _SYNC_CARDS:
        draw_step(fig, x, 200, 300, 212, n, title, lines, fill=fill, size=13, gap=22)
    fig.text(70, 444, "Relative Latency (log visual):", size=15, color="#1e1e1e")
    for i, (lb, fr, fl) in enumerate(_LAT_BARS):
        y = 452 + i * 26
        fig.text(310, y + 14, lb, size=13, color=MUTED)
        parts.hbar(fig, 495, y, 860, fr, h=18, fill=fl)


def _draw_xor_zoom(fig) -> None:
    parts.panel(
        fig, 44, 560, 796, 376, "2. Zoom: Why Baseten XOR + zstd Crushes FullFT RL Weights to 1.63%",
        fill=VIOLET_BG, size=18, sub="Measured live on real Qwen/Qwen3-0.6B FullFT after 1 real RL AdamW step",
    )
    parts.box(
        fig, 68, 646, 748, 130,
        [("Bit-Level Mechanism (BF16 = 2 bytes/param; 1-bit sign, 8-bit exp, 7-bit mantissa)", 14, "#1e1e1e"),
         ("step k   bytes : [ 3F 80 | 3F 80 | 3E 4C | 3F 80 | 40 12 ]  (raw 1,136.88 MiB)", 13, MUTED),
         ("step k+1 bytes : [ 3F 80 | 3F 80 | 3E 4D | 3F 80 | 40 12 ]  (lr=1e-6 changes <1% of bytes!)", 13, MUTED),
         ("XOR diff bytes : [ 00 00 | 00 00 | 00 01 | 00 00 | 00 00 ]  -> zstd crushes 0x00 runs -> 18.51 MiB", 13, T_VIOLET),
         ("Patch rollout  : bytes(k) XOR diff == bytes(k+1) (100% bit-exact, zero drift)", 13, T_GREEN)],
        fill="#ffffff",
    )
    parts.box(
        fig, 68, 794, 748, 124,
        [("LR Sensitivity Finding (Measured Live on Qwen3-0.6B FullFT):", 15, "#1e1e1e"),
         ("lr = 1e-6 (standard RL) : 99.394% identical bytes -> 18.51 MiB (1.628% BW!)", 14, T_GREEN),
         ("lr = 1e-5 (10x step)    : 95.128% identical bytes -> 101.94 MiB (8.966% BW, 5.5x larger)", 14, T_ORANGE),
         ("Trade-off: XOR shines on FullFT + slow WAN links; LoRA stays 33 MiB even at 10x LR.", 13, MUTED)],
        fill="#ffffff",
    )


def _draw_r3_shift(fig) -> None:
    parts.panel(
        fig, 860, 560, 536, 376, "3. End-to-End Impact (R2 -> R3)",
        fill=GREEN_BG, size=18, sub="Weight sync vanishes; straggler bubble stands alone",
    )
    parts.box(
        fig, 884, 646, 488, 130,
        [("Synthetic Step (Qwen3-1.7B, 3-Seed Median)", 15, "#1e1e1e"),
         ("R2 (Disk):   97.08 s  | Sync = 76.96 s (79.3%)", 13, T_RED),
         ("R3 (Direct): 20.67 s  | Sync =  1.25 s ( 6.1%)", 13, T_GREEN),
         ("             (5.00x faster than R0's 103.43 s!)", 13, T_BLUE),
         ("             Bubble = 14.01 s (67.8% of step!)", 13, T_ORANGE)],
        fill="#ffffff",
    )
    parts.box(
        fig, 884, 794, 488, 124,
        [("Countdown-4 (12 Steps, LoRA Hot-Swap, No Sleep)", 15, "#1e1e1e"),
         ("vLLM (0.48) + Packed Trainer stay co-resident!", 13, MUTED),
         ("Step time: ~40 s (R1 Disk) -> 4.45 s (R3 LoRA)", 13, T_GREEN),
         ("Weight Sync: 0.039 s (0.88%) | k3 KL = 0.00117", 13, T_BLUE)],
        fill="#ffffff",
    )


def build():
    fig = new_fig("03-weight-sync-4way", seed=33)
    draw_header(
        fig, "R3: The 4-Way Weight Sync Spectrum",
        "Disk vs. GPU-Direct vs. LoRA Hot-Swap (33 MiB) vs. Baseten Bit-Exact XOR + zstd (1.63% BW)",
        [(RED, "Disk Wall"), (BLUE, "GPU-Direct"), (GREEN, "LoRA Delta"), (VIOLET, "XOR + zstd")],
    )
    _draw_four_paths(fig)
    _draw_xor_zoom(fig)
    _draw_r3_shift(fig)
    return fig
