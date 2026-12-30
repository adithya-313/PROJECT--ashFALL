# File: scripts/laptop_run_level25.py
# Purpose: The laptop part of Level 25 in one command: start the real language model, evaluate it, measure, push.
"""
It is the laptop run of Level 24 (scripts/laptop_run.py, which describes the steps) with another list of commands:

    py -3.12 -m scripts.laptop_run_level25 --stop-other-projects

The first run downloads about 12 GB: the image of the model server and the model. On a slow connection do that before,
as often as needed: py -3.12 -m scripts.copilot_group download. Nothing is deleted.

With --speed-only it measures the decisions beside the copilot again and leaves the other results as they are.
"""

from __future__ import annotations

import sys

from scripts import laptop_run

BRANCH = "feature/level-25-stack-and-showcase"
REPORTS = "reports/copilot"

COMMANDS: dict[str, tuple[list[str], list[str]]] = {
    "start the copilot group": (["-m", "scripts.copilot_group", "start"], [f"{REPORTS}/preflight.json"]),
    "200 explanations": (
        ["-m", "evaluation.run_copilot_evaluation"],
        [f"{REPORTS}/{name}" for name in (
            "evaluation.json", "texts.json", "requests.json", "review.md", "review_key.json"
        )],
    ),
    "ten minutes without a pause": (["-m", "benchmarks.copilot_soak"], [f"{REPORTS}/soak.json"]),
    "decisions beside a busy copilot": (
        ["-m", "benchmarks.copilot_busy_decisions"], [f"{REPORTS}/busy_decisions.json"],
    ),
    "stop the copilot group": (["-m", "scripts.copilot_group", "stop"], []),
}
#: What is pushed although its command failed, because it shows why. laptop_run allows one file per name; the second
#: name belongs to no command, so its file is pushed whenever it exists.
UNFINISHED = {
    "200 explanations": f"{REPORTS}/evaluation.json",
    "texts of the 200 explanations": f"{REPORTS}/texts.json",
    "ten minutes without a pause": f"{REPORTS}/soak.json",
    "decisions beside a busy copilot": f"{REPORTS}/busy_decisions.json",
}

#: The laptop run of Level 24 leaves some of these changed, also after it passed.
LEFTOVERS = tuple(laptop_run.UNFINISHED.values())


#: With --speed-only: only the decisions beside the copilot. The ten minutes stay out, because the laptop is hot after
#: them: a fixed piece of work then took 24.6 instead of 17.6 ms (30 December 2026).
SPEED_ONLY = ("start the copilot group", "decisions beside a busy copilot", "stop the copilot group")


def set_up(speed_only: bool = False) -> None:
    """Gives laptop_run the work of this level."""
    laptop_run.BRANCH = BRANCH
    chosen = SPEED_ONLY if speed_only else tuple(COMMANDS)
    laptop_run.COMMANDS = {name: COMMANDS[name] for name in chosen}
    laptop_run.UNFINISHED = {name: path for name, path in UNFINISHED.items() if name in chosen}
    laptop_run.LEFTOVERS = LEFTOVERS
    laptop_run.SEARCHES = {}
    laptop_run.SPEED_CHECK = "decisions beside a busy copilot"
    laptop_run.NEEDS_A_CALM_LAPTOP = ("ten minutes without a pause", "decisions beside a busy copilot")
    laptop_run.REPORT_PATH = laptop_run.REPO_ROOT / REPORTS / "laptop_run.txt"


if __name__ == "__main__":
    speed_only = "--speed-only" in sys.argv
    if speed_only:
        # laptop_run reads the other words of the command itself and would refuse one it does not know.
        sys.argv.remove("--speed-only")
    set_up(speed_only)
    raise SystemExit(laptop_run.main())
