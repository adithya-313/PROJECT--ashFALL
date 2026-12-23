# File: scripts/write_handoff.py
# Purpose: Generates docs/handoff/level_NN.md for the requested level from repository sources: config keys added,
#          console and Testbed endpoints from the OpenAPI files, issue-register entries for that level, verification
#          commands, and the level's own notes (up to Level 21, the architect's fixed sentence).

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
HANDOFF_DIR = REPO_ROOT / "docs" / "handoff"
LEVEL_TITLES: dict[int, str] = {
    20: "console foundation",
    21: "the action chooser",
    22: "analyst queue, shadow log, simulated analyst and case API",
}
#: The commit each level's config keys are compared with. Levels not named here keep the Level 19 base.
DEFAULT_BASE_REF = "origin/level-19"
LEVEL_BASE_REFS: dict[int, str] = {
    22: "3e7b8ae9c4d3a70ba7da345dd8674f600cef5794",
}
ARCHITECT_LINE = (
    "Account-level risk is not live: Level 19's task 'streaming recomputation of account risk' was not built; "
    "Level 21's preflight decides where it is built, because the action chooser needs account risk."
)

#: Decisions and limits a later reader cannot see from the code alone, one bullet per line.
LEVEL_NOTES: dict[int, tuple[str, ...]] = {
    22: (
        "Which decisions become cases: account decisions whose chosen action is not no_action. Held payments are "
        "deferred (22-1), because a payment case names the sender, who may be the victim.",
        "Queue order: the harm that keeps running while a case waits. With an action in force it is that action's "
        "expected harm; with none in force (waiting for approval, rejected, released or expired) it is the harm of "
        "doing nothing.",
        "A verdict closes the case and writes exactly one label. Approving or rejecting changes the action and "
        "writes no label.",
        "Known limitation: clearing a person does not release their lien. That still needs an appeal.",
        "Training counts only labels with verdict fraud as positive. Before Level 22 every label counted, so a "
        "not_fraud label would have taught the model that a cleared account is a mule.",
        "shadow_log is a view over bank_decision_requests, feature_log, decisions and labels, so no fact is stored "
        "twice and the decision path has no new write. It must keep security_invoker = true, or every bank would "
        "see every bank's rows.",
        "The outcome of a payment stays empty when the receiving account is at another bank, because a bank cannot "
        "see another bank's labels.",
        "A person's decision gets the bank's newest event time in the run, never the wall clock and never a time "
        "before the case or task was opened.",
        "Console writes need CONSOLE_WRITES_ENABLED=true and a JSON content type. The console has no login, so this "
        "is for local use only.",
        "The simulated analyst lives in evaluation/simulated_analyst.py, because it needs the hidden truth. Its "
        "labels carry via = simulated_analyst. It does not answer approval tasks.",
        "Nothing outside the showcases and tests creates account decisions yet, so a running system has no cases "
        "until a later level calls decisions/action_runner.py (decide_and_store).",
        "No traces table and no trace on the case page yet: Level 23 adds both.",
        "Screens (part 22u): the case queue, the case page with the verdict panel, Investigate for one payment, the "
        "approvals with their answers and the shadow log. Investigate follows Console v2 round 3; the queue and the "
        "shadow log had no mockup and are built from the same design system.",
        "On Investigate, other payments to the same receiver come from the bank's newest 500 decisions only, because "
        "no endpoint searches by receiver. The page says so.",
        "The part 22u evidence (reports/showcase/level_22/part_u/evidence.json) names the machine it was recorded on. "
        "Its full run needs Postgres, Node and a browser, but no Docker.",
    ),
}
LEVEL_COMMANDS: dict[int, tuple[str, ...]] = {
    22: (
        "py -3.12 -m showcase --level 22",
        "py -3.12 -m showcase --level 22 --part u",
        "py -3.12 -m pytest -q -p no:cacheprovider tests/integration/test_analyst_cases.py "
        "tests/integration/test_console_cases.py tests/integration/test_shadow_log.py "
        "tests/integration/test_simulated_analyst.py",
    ),
}


def output_path(level: int) -> Path:
    """The handoff file path for one level, for example docs/handoff/level_21.md."""
    return HANDOFF_DIR / f"level_{level:02d}.md"


def config_keys_added(base_ref: str = DEFAULT_BASE_REF) -> list[str]:
    """The config keys added in the diff of core/config.py against the given base commit."""
    merge_base = subprocess.run(
        ["git", "merge-base", "HEAD", base_ref],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    diff = subprocess.run(
        ["git", "diff", f"{merge_base}..HEAD", "--", "core/config.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    keys: list[str] = []
    for line in diff.splitlines():
        if not line.startswith("+") or line.startswith("+++"):
            continue
        stripped = line[1:].strip()
        if ":" in stripped and "=" in stripped:
            # Pydantic field lines look like "name: type = default".
            name = stripped.split(":", 1)[0].strip()
            if name and name not in keys and not name.startswith("#"):
                keys.append(name)
    return keys


def openapi_paths(file_name: str) -> list[str]:
    """The paths listed in one OpenAPI document, sorted."""
    document = json.loads((REPO_ROOT / "ui" / "openapi" / file_name).read_text(encoding="utf-8"))
    return sorted(document.get("paths", {}).keys())


def level_issues(level: int) -> list[tuple[str, str, str]]:
    """The issue-register entries that name one level, as (id, status, title)."""
    document = yaml.safe_load((REPO_ROOT / "config" / "issues_v2.yaml").read_text(encoding="utf-8"))
    issues = document.get("issues", {})
    rows: list[tuple[str, str, str]] = []
    for issue_id, entry in issues.items():
        if isinstance(entry, dict) and level in entry.get("levels", []):
            rows.append((str(issue_id), str(entry.get("status", "")), str(entry.get("title", ""))))
    return sorted(rows)


def build_document(level: int) -> str:
    """Assemble the handoff document for one level."""
    lines: list[str] = []
    title = LEVEL_TITLES.get(level)
    lines.append(f"# Level {level} handoff: {title}" if title else f"# Level {level} handoff")
    lines.append("")
    lines.append("Generated by `scripts/write_handoff.py`.")
    lines.append("")

    lines.append(f"## Config keys added in Level {level}")
    lines.append("")
    for key in config_keys_added(LEVEL_BASE_REFS.get(level, DEFAULT_BASE_REF)):
        lines.append(f"- `{key}`")
    lines.append("")

    lines.append("## Console endpoints")
    lines.append("")
    for path in openapi_paths("engine.json"):
        if path.startswith("/v1/console"):
            lines.append(f"- `{path}`")
    lines.append("")

    lines.append("## Testbed endpoints")
    lines.append("")
    for path in openapi_paths("testbed.json"):
        lines.append(f"- `{path}`")
    lines.append("")

    lines.append(f"## Issue entries for Level {level}")
    lines.append("")
    for issue_id, status, issue_title in level_issues(level):
        lines.append(f"- `{issue_id}` ({status}): {issue_title}")
    lines.append("")

    lines.append("## Verification commands")
    lines.append("")
    default_commands = (
        "py -3.12 -m ruff check scripts/write_handoff.py tests/unit/test_write_handoff.py",
        "py -3.12 -m mypy scripts/write_handoff.py tests/unit/test_write_handoff.py",
        "py -3.12 -m pytest -q -p no:cacheprovider tests/unit/test_write_handoff.py",
    )
    for command in LEVEL_COMMANDS.get(level, default_commands):
        lines.append(f"- `{command}`")
    lines.append("")

    notes = LEVEL_NOTES.get(level)
    if notes is None:
        lines.append("## Account-level risk")
        lines.append("")
        lines.append(ARCHITECT_LINE)
    else:
        lines.append("## Decisions and limits")
        lines.append("")
        for note in notes:
            lines.append(f"- {note}")
    lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Parse the required --level and write docs/handoff/level_NN.md."""
    parser = argparse.ArgumentParser(description="Generate a level handoff note.")
    parser.add_argument("--level", type=int, required=True, help="level number to generate")
    args = parser.parse_args(argv)
    path = output_path(args.level)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_document(args.level), encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
