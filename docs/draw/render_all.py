"""Render all rl-ladder Excalidraw schematics and assert 0 layout problems."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import SKETCH_ROOT  # noqa: E402
from sketch.render import render  # noqa: E402

OUT_DIR = HERE.parent / "img"


def render_modules(module_names: list[str]) -> int:
    """Render listed figure modules at 2x Retina and fail if any layout issues occur."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    total_issues = 0
    for name in module_names:
        mod = __import__(name)
        fig = mod.build()
        rep = render(fig, OUT_DIR, scale=2)
        issues = rep.get("problems") or rep.get("issues") or []
        print(f"{fig.name}: {len(issues)} problems | {issues[:3]}")
        total_issues += len(issues)
    return total_issues


def main() -> None:
    targets = sys.argv[1:] or [
        "fig1_ladder",
        "fig2_sleep_packing",
        "fig3_weight_sync",
        "fig4_mismatch",
        "fig5_async_pool",
    ]
    issues = render_modules(targets)
    raise SystemExit(1 if issues else 0)


if __name__ == "__main__":
    main()
