# File: scripts/level21_tradeoff_chart.py
# Purpose: Draw the Level 21b SIMULATED trade-off chart from reports/level_21/tradeoff.json: money protected
#          (Rs crore) against weighted genuine restriction-days, one line per policy, each point labelled by
#          its parameter. Kept outside evaluation/ so core/imports_check.py never sees a matplotlib import there.
"""
WHAT: Reads a trade-off JSON document and writes the chart PNG. Two lines: least_harm(k) and freeze_only(t).
WHY: The evaluation module must run where matplotlib is not installed (core, showcase and evaluation are
scanned by core/imports_check.py; matplotlib lives only in requirements-ml.txt). Drawing lives in this script.

Run from the repo root:
    python scripts/level21_tradeoff_chart.py --json reports/level_21/tradeoff.json --out reports/level_21/tradeoff.png
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

from core.frozen_artifacts import guarded_write_bytes  # noqa: E402

PAISE_PER_CRORE_RUPEES: int = 1_000_000_000
POLICY_LABELS: tuple[tuple[str, str], ...] = (("least_harm", "least_harm(k)"), ("freeze_only", "freeze_only(t)"))


def make_chart_png(document: dict[str, Any]) -> bytes:
    """Draw the trade-off chart and return it as PNG bytes. matplotlib is imported here so it stays optional."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    worlds_used = int(document["worlds_used"])
    worlds_available = int(document["worlds_available"])
    policies = document["policies"]
    figure, axis = plt.subplots(figsize=(8.0, 5.5))
    for policy_name, label in POLICY_LABELS:
        points = sorted(policies[policy_name], key=lambda point: float(point["param"]))
        xs = [float(point["genuine_restriction_days"]) for point in points]
        ys = [int(point["money_protected_paise"]) / PAISE_PER_CRORE_RUPEES for point in points]
        axis.plot(xs, ys, marker="o", label=label)
        for x_value, y_value, point in zip(xs, ys, points, strict=True):
            axis.annotate(
                f"{float(point['param']):g}",
                (x_value, y_value),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
            )
    axis.set_xlabel("weighted genuine restriction-days")
    axis.set_ylabel("money protected (Rs crore)")
    axis.set_title(f"Least-harm vs freeze-only trade-off (SIMULATED, {worlds_used} of {worlds_available} test worlds)")
    axis.legend()
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=150)
    plt.close(figure)
    return buffer.getvalue()


def main(argv: list[str] | None = None) -> int:
    """Read the trade-off JSON and write the chart PNG to the requested path."""
    parser = argparse.ArgumentParser(description="Draw the SIMULATED Level 21b trade-off chart.")
    parser.add_argument("--json", required=True, help="trade-off JSON written by evaluation/level21_tradeoff.py")
    parser.add_argument("--out", required=True, help="where to write the chart PNG")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    json_path = Path(args.json)
    out_path = Path(args.out)
    document: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    guarded_write_bytes(out_path, make_chart_png(document))
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
