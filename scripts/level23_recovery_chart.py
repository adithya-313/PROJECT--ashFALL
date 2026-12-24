# File: scripts/level23_recovery_chart.py
# Purpose: Draw the Level 23 SIMULATED chart from reports/level_23/recovery.json: the share of the stolen money held
#          against how long the victim waited, for the money tracer and for the one-hop baseline of Level 13.
#          matplotlib stays in scripts/ because core/imports_check.py keeps it out of evaluation/ and showcase/.
"""
WHAT: Two lines with their 95% ranges, and below them what victims got back. Every number comes from the JSON file.
HOW:  python scripts/level23_recovery_chart.py --json reports/level_23/recovery.json --out reports/level_23/recovery.png
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from core.frozen_artifacts import guarded_write_bytes  # noqa: E402

METHODS: tuple[tuple[str, str, str], ...] = (
    ("tracer", "money tracer", "#C2410C"),
    ("one_hop", "one hop (Level 13 baseline)", "#475569"),
)


def delay_label(minutes: int) -> str:
    """A delay as people say it: at once, 30 min, 3 h, 7 days."""
    if minutes == 0:
        return "at once"
    if minutes < 60:
        return f"{minutes} min"
    if minutes < 24 * 60:
        return f"{minutes // 60} h"
    days = minutes // (24 * 60)
    return "1 day" if days == 1 else f"{days} days"


def make_chart_png(document: dict[str, Any]) -> bytes:
    """Draws the chart and returns it as PNG bytes. The delays are evenly spaced, so the axis is not to scale."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = document["points"]
    places = list(range(len(points)))
    figure, axis = plt.subplots(figsize=(9.0, 5.2))
    for method, label, color in METHODS:
        held = [point[method]["held_share"] * 100 for point in points]
        low = [point[method]["held_share_95"][0] * 100 for point in points]
        high = [point[method]["held_share_95"][1] * 100 for point in points]
        returned = [point[method]["returned_share"] * 100 for point in points]
        axis.plot(places, held, marker="o", color=color, linewidth=2, label=f"held: {label}")
        axis.fill_between(places, low, high, color=color, alpha=0.12, linewidth=0)
        axis.plot(places, returned, linestyle="--", color=color, linewidth=1.3, label=f"returned: {label}")
        # The first and last value are written out; the lines cross no label there.
        above = method == "tracer"
        for place in (places[0], places[-1]):
            axis.annotate(f"{held[place]:.1f}%", (place, held[place]), textcoords="offset points",
                          xytext=(0, 8 if above else -16), ha="center", fontsize=9, color=color)
    axis.set_xticks(places, [delay_label(int(point["delay_minutes"])) for point in points])
    axis.set_ylim(0, None)
    axis.set_xlabel("time between the last stolen payment and the complaint (steps are not to scale)")
    axis.set_ylabel("share of the stolen money (%)")
    axis.set_title(
        f"SIMULATED: victim money held and returned, {document['worlds']} test worlds, "
        f"{document['complaints']:,} complaints"
    )
    axis.grid(True, axis="y", alpha=0.3)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.legend(frameon=False, fontsize=9)
    last = points[-1]
    figure.text(
        0.01, 0.01,
        f"The world has no crypto exchange. Of the {last['tracer']['held_share']:.1%} the tracer holds at "
        f"{delay_label(int(last['delay_minutes']))}, {last['tracer']['at_collectors_share']:.1%} rests at crypto "
        "collectors and would be gone in real life.",
        fontsize=8, color="#475569",
    )
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=150, metadata={"Software": None})
    plt.close(figure)
    return buffer.getvalue()


def main() -> int:
    """Reads the JSON file and writes the picture."""
    parser = argparse.ArgumentParser(description="Draw the SIMULATED Level 23 recovery chart.")
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    guarded_write_bytes(arguments.out, make_chart_png(json.loads(arguments.json.read_text(encoding="utf-8"))))
    print(f"wrote {arguments.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
