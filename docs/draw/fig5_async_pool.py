"""Fig 5: R6 Disaggregated Async Pool + Live 1-GPU HTTP Policy Trade-offs & R7 Race Plan."""

from __future__ import annotations

from common import (
    BLUE, BLUE_BG, GRAY_BG, GREEN, GREEN_BG, MUTED, ORANGE, ORANGE_BG,
    RED, RED_BG, T_BLUE, T_GREEN, T_ORANGE, T_RED, T_VIOLET, VIOLET, VIOLET_BG,
    draw_header, draw_step, new_fig, parts,
)


def _draw_async_topology(fig) -> None:
    parts.panel(
        fig, 44, 102, 1352, 266, "1. R6 Disaggregated Async Architecture (Target: 4x H100 = 3 Rollout + 1 Trainer)",
        fill=BLUE_BG, size=19, sub="Breaks R4b's 71.8% synchronous straggler bubble by decoupling rollout GPUs from the trainer GPU",
    )
    draw_step(fig, 68, 198, 336, 148, 1, "Rollout Pool (3 GPUs)", [
        "3 vLLM HTTP servers stream",
        "completions continuously.",
        "Matches ~75/25 rollout/train",
        "cost split from R0-R4b!",
    ], fill="#ffffff")
    fig.arrow([(410, 272), (456, 272)], sw=2.2)
    draw_step(fig, 464, 198, 372, 148, 2, "Bounded Queue (staleness <= D)", [
        "Enforces v(train) - v(traj) <= D",
        "Sweep D in {0, 1, 2, 4}.",
        "Drops expired items; masks stale",
        "prefix tokens on partial resumes.",
    ], fill=VIOLET_BG)
    fig.arrow([(842, 272), (888, 272)], sw=2.2)
    draw_step(fig, 896, 198, 476, 148, 3, "Trainer Pool (1 GPU) + Async Push", [
        "Pops ready packed batches non-stop (0% bubble!)",
        "Updates theta_k -> theta_{k+1} via FP32+CISPO/GSPO",
        "Pushes weights back via NVLink NCCL / LoRA / XOR",
        "Rollout servers hot-swap without stalling fleet!",
    ], fill=ORANGE_BG)


def _draw_live_http_comparison(fig) -> None:
    parts.panel(
        fig, 44, 388, 868, 548, "2. Live 1-GPU HTTP Benchmark on vLLM Serve (Qwen3-1.7B, 9x256 + 1x2,048 tok)",
        fill="#ffffff", size=19, sub="Real asyncio + httpx pool tested live on RTX 4070 SUPER (USD 0)",
    )
    policies = [
        (482, "wait (Sync Barrier)", RED_BG, T_RED, 0.96, RED,
         "18.04 s | 241 tok/s | 10/10 done | mean len 435.2 | 0 aborts",
         "All 9 short slots sit idle waiting 15.7 s for the single 2,048-tok straggler."),
        (618, "abort (/abort tail cutoff, quorum 85%)", ORANGE_BG, T_ORANGE, 0.13, ORANGE,
         "2.35 s (7.68x faster!) | 981 tok/s (4.07x!) | 9/10 done | mean len 256.0!",
         "Destroys bubble immediately, BUT kills 100% of long reasoning chains (length bias!)."),
        (754, "partial (AReaL interruptible rollouts, chunk=512)", GREEN_BG, T_GREEN, 0.94, GREEN,
         "17.83 s total (-0.2 s vs wait!) | 3 resumes | versions [0,1,2,3] | mean len 435.2!",
         "Short seqs ship to Trainer in ~2.3 s; straggler pauses/resumes across v0..v3 with 0 bias!"),
    ]
    for y, title, bg, col, bar_frac, bar_fill, stats, why in policies:
        rid = f"pol_{y}"
        fig.rect(68, y, 820, 120, fill=bg, rid=rid)
        fig.text(90, y + 26, title, size=15, color=col, box=rid)
        fig.text(90, y + 48, stats, size=13, color="#1e1e1e", box=rid)
        parts.hbar(fig, 90, y + 60, 770, bar_frac, h=18, fill=bar_fill)
        fig.text(90, y + 102, why, size=12, color=MUTED, box=rid)
    fig.text(72, 916, "Dry-run sweep (D=0..4): partial stale-token mask drops monotonically 26.7% (D=0) -> 19.1% (D=2) -> 11.4% (D=4).", size=13, color=MUTED)


def _draw_r7_race_card(fig) -> None:
    parts.panel(
        fig, 932, 388, 464, 548, "3. R7 Matched 4x H100 Race Blueprint",
        fill=GREEN_BG, size=18, sub="100% dry-run verified locally; 1 script to launch",
    )
    parts.box(
        fig, 956, 482, 416, 134,
        [("Matched Apple-to-Apple Controls", 15, "#1e1e1e"),
         ("Model: Qwen/Qwen3-1.7B (LoRA r=16, 7 linears)", 13, MUTED),
         ("Topology: 3 Rollout GPUs + 1 Trainer GPU", 13, MUTED),
         ("Staleness: D = 2 | T = 1.0 | G = 4 | 256 tok", 13, MUTED),
         ("Budget: 1 burst ~2-2.5 hr (~USD 20-35)", 13, T_GREEN)],
        fill="#ffffff",
    )
    parts.box(
        fig, 956, 634, 416, 132,
        [("Competitor 1: PrimeIntellect prime-rl", 15, T_BLUE),
         ("Config: race configs / prime rl 4xh100.toml", 13, MUTED),
         ("Stack: 3x vLLM DP + 1x FSDP2 async", 13, MUTED),
         ("Validated TOML schema locally (USD 0)", 13, T_GREEN)],
        fill=BLUE_BG,
    )
    parts.box(
        fig, 956, 784, 416, 132,
        [("Competitor 2: Ant Group AReaL", 15, T_VIOLET),
         ("Config: race configs / areal 4xh100.yaml", 13, MUTED),
         ("Stack: sglang d3p1t1 + fsdp d1p1t1 + partial", 13, MUTED),
         ("Validated YAML + burst script (--dry-run OK)", 13, T_GREEN)],
        fill=VIOLET_BG,
    )


def build():
    fig = new_fig("05-async-disaggregated-pool", seed=55)
    draw_header(
        fig, "R6 + R7: Disaggregated Async & Production Race",
        "Breaking the 71.8% straggler bubble: wait vs. /abort vs. AReaL partial rollouts (live HTTP tested)",
        [(BLUE, "Rollout Pool"), (ORANGE, "Trainer / Abort"), (GREEN, "Partial Win"), (VIOLET, "Queue / AReaL")],
    )
    _draw_async_topology(fig)
    _draw_live_http_comparison(fig)
    _draw_r7_race_card(fig)
    return fig
