"""Shared Excalidraw palette and layout primitives for oss/rl-ladder figures."""

from __future__ import annotations

import os
import sys
from pathlib import Path

SKETCH_ROOT = Path(
    os.environ.get("SKETCH_ROOT", str(Path(__file__).resolve().parents[4] / "src" / "notes"))
)
if str(SKETCH_ROOT) not in sys.path:
    sys.path.insert(0, str(SKETCH_ROOT))

from sketch import parts  # noqa: E402
from sketch.core import Figure, est_width  # noqa: E402

BLUE, BLUE_BG = "#a5d8ff", "#e7f5ff"
ORANGE, ORANGE_BG = "#ffd8a8", "#fff4e6"
GREEN, GREEN_BG = "#b2f2bb", "#ebfbee"
RED, RED_BG = "#ffc9c9", "#fff5f5"
GRAY, GRAY_BG = "#e9ecef", "#f8f9fa"
VIOLET, VIOLET_BG = "#d0bfff", "#f3f0ff"
YELLOW, YELLOW_BG = "#ffec99", "#fff9db"
T_RED, T_GREEN, T_BLUE, T_ORANGE = "#e03131", "#2f9e44", "#1971c2", "#d9480f"
T_VIOLET, MUTED, FAINT = "#6741d9", "#495057", "#868e96"

WIDTH, HEIGHT, RIGHT = 1440, 960, 1396


def new_fig(name: str, seed: int, *, height: int = HEIGHT) -> Figure:
    """Create a 1440px Excalidraw canvas."""
    return Figure(name, WIDTH, height, seed=seed)


def draw_header(
    fig: Figure, title: str, subtitle: str, legend_entries: list[tuple[str, str]]
) -> None:
    """Draw title, subtitle, and top-right color legend."""
    fig.text(44, 46, title, size=26)
    fig.text(44, 76, subtitle, size=15, color=MUTED)
    total_w = sum(22 + est_width(lb, 14) + 24 for _, lb in legend_entries) - 24
    parts.legend(fig, RIGHT - total_w, 46, legend_entries, size=14, chip=14, gap=24)


def draw_step(
    fig: Figure, x: float, y: float, w: float, h: float,
    n: int, title: str, lines: list[str], *, fill: str | None = None, size: int = 14, gap: int = 20,
) -> str:
    """Draw a numbered step card with top-left circled badge."""
    rid = f"step{len(fig.items)}"
    fig.rect(x, y, w, h, fill=fill, rid=rid)
    parts.badge(fig, x, y, n, r=15)
    fig.text(x + 22, y + 28, title, size=17, box=rid)
    if lines:
        parts.text_lines(fig, x + 22, y + 52, lines, size=size, gap=gap, box=rid, color=MUTED)
    return rid


def draw_stacked_bar(
    fig: Figure, x: float, y: float, max_w: float, h: float,
    segments: list[tuple[float, str, str]], total_scale: float,
) -> None:
    """Draw a horizontal stacked bar proportional to total_scale seconds."""
    cur_x = x
    for val, fill, stroke in segments:
        if val <= 0:
            continue
        seg_w = max(3.0, max_w * (val / total_scale))
        fig.rect(cur_x, y, seg_w, h, fill=fill, stroke=stroke, sw=1.2, radius=3, rough=0.4)
        cur_x += seg_w
