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
    23: "the money tracer",
    25: "the analyst copilot and the shared LLM layer",
}
#: The commit each level's config keys are compared with. Levels not named here keep the Level 19 base.
DEFAULT_BASE_REF = "origin/level-19"
LEVEL_BASE_REFS: dict[int, str] = {
    22: "3e7b8ae9c4d3a70ba7da345dd8674f600cef5794",
    23: "0cc05d4eb679a8a881ddf7734ab1b31e7b1cd75c",
    25: "4ef57e4175744ca1f80687812df6b741d3e87f18",
}
#: The commit a finished level ended with, so later keys are not listed as its own. Others are compared with HEAD.
LEVEL_END_REFS: dict[int, str] = {
    22: "0cc05d4eb679a8a881ddf7734ab1b31e7b1cd75c",
    23: "18589c39e6f37494590856b4c2fec518f18aaaf1",
}
ARCHITECT_LINE = (
    "Account-level risk was not live at the end of this level: Level 19's task 'streaming recomputation of account "
    "risk' was left open. It was built in Level 23c (amendment A-079), behind LIVE_ACCOUNT_RISK_ENABLED, which is off "
    "by default."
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
    23: (
        "A trace starts with a complaint (POST /v1/complaints) or with another bank's hold request, and only when "
        "MONEY_TRACER_ENABLED=true. The switch is off by default; without it nothing changes.",
        "The walk (decisions/money_trace.py) keeps every amount under FIFO and proportional. The hold rule in "
        "config/money_tracer.yaml (fifo) decides how much is held; the other rule is for comparison.",
        "Inside one mixed payment the victim's part counts first. No Indian rule on the method was found, so this is a "
        "policy choice.",
        "A trace looks at one moment, the arrival of the complaint or the request. It is stored in one transaction with "
        "its liens and hold requests, so a trace that lost its connection starts again and never asks twice.",
        "Rows that do not add up make the trace failed, with no amounts. A wrong amount could hold a stranger's money.",
        "The walk stops at genuine shops, cash, another bank, and at the victim's own account. The disputed payment's "
        "receiver is followed even when it is a shop, because the complaint names it.",
        "Between banks a payment is named, never an account (docs/interfaces/national_systems.md).",
        "Liens go through the Level 21 chooser and are capped at the victim's part and at the free balance, so two "
        "complaints never hold the same rupee.",
        "Held is not returned (L3). ashFALL records no return; the returned share exists only in the SIMULATED result.",
        "Recovery (reports/level_23/recovery.json, 120 test worlds): the tracer is clearly better than one hop only when "
        "the victim calls about 12 hours or more after the theft. Within 6 hours the difference is within chance.",
        "The baseline and the tracer are compared on the victim's own money. The baseline also holds other money on the "
        "account; that share is stored beside it (one_hop_any_money_share). This distinction was made after a first look "
        "at 10 test worlds, because two victims were counted for the same rupee.",
        "Live account risk (part 23c, A-079, closes 23-2): with LIVE_ACCOUNT_RISK_ENABLED=true the live bank "
        "pipeline scores an account again once the watermark has passed its new events. Set the switch for the "
        "pipeline and for the API. It is off by default; an account without a day-close score is then skipped as "
        "no_prior_day_score, as before.",
        "Only liens and cases read live scores (features/live_risk_store.py). Payment decisions keep reading day-close "
        "scores, because the payment model was trained on daily snapshots.",
        "Why it exists, SIMULATED, measured on 120 test worlds before it was built: 498 mule accounts had a first "
        "complaint. 50 of them had no score at that moment, and 117 more had a score from before the disputed payment. "
        "Of the 448 with a score, the share that reaches the lien cutoff at Rs 5,000 / 20,000 / 1,00,000 was 79.5 / "
        "89.5 / 91.8 percent for persons (390) and 87.9 / 98.3 / 100 percent for shops (58). These were daily scores; "
        "live ones have not been measured on the test worlds.",
        "Limits of live account risk: on a quiet topic the watermark stands still, so an account waits for the next "
        "message; a complaint that arrives before the score is skipped once and not tried again; opening an account "
        "counts as an event, so a new account has a live score before its first payment.",
        "The part 23c showcase (reports/showcase/level_23/part_c/evidence.json) runs on the replay engine with the "
        "world's clock and needs Triton and Kafka for its full run. Its world, seed 544, was chosen because it leads "
        "to a lien: of 25 similar complaints in the search, 12 did.",
        "Decision latency on the author's laptop (python -m benchmarks.live_risk_latency, median of three p99 values): "
        "70.6 ms per decision and 32.6 ms for features alone; 87.5 ms and 41.1 ms while live scoring ran on the same "
        "Postgres, Redis and Triton. The limits are 100 and 50 ms. One of the three runs without live scoring reached "
        "100.4 ms; the pre-registered verdict is the median. Live scoring needed about 4.5 seconds for a round "
        "of 128 accounts, about 21 accounts a second.",
        "Part 23d (A-080) made the facts under live scores correct. A poller that reads a full batch leaves its "
        "watermark where it was, and the first pass that is not full moves it (features/ingest_watermark.py, "
        "watermark_after_poll; closes 23-3). During a backlog a live score therefore comes later, never from half the "
        "facts.",
        "A complaint and its trace are stored by one function in one transaction (api/v1/bank_service.py, "
        "store_complaint; closes 23-4). The HTTP route follows MONEY_TRACER_ENABLED. The in-process client and the "
        "replay have their own option trace_complaints, off by default and written in the dataset manifest as "
        "complaints_traced; they never read the environment.",
        "replay/engine_day.py runs a recorded world through the whole engine: day close, live scores, traces and "
        "liens, each as an option that is off by default. With all of them off a dataset keeps its hash.",
        "decisions.risk_source (live or day_close) and decisions.risk_scored_at say which account score a decision "
        "was made with (migration 0028; closes 23-5). Both are empty for payment cases and older rows. No API or "
        "screen shows them yet; Level 25 does that.",
        "Open: a crypto exchange in the world (23-1).",
        "Screens (part 23u): the trace list with the recovery chart, one trace as a picture (React Flow), and the same "
        "picture on the case page. They follow a mockup drawn before they were built. A bank's screen shows other "
        "banks only as a box with the answer to its hold request; the reader switches the bank to go on.",
        "The part 23u evidence (reports/showcase/level_23/part_u/evidence.json) needs Postgres, Node and a browser for "
        "its full run, but no Docker.",
        "asyncpg is 0.32.0. Up to 0.31.0 a connection ended by Postgres could keep its pool place for ever.",
    ),
    25: (
        "Everything here is off until it is started: docker-compose.llm.yml is a file and a profile of its own, and "
        "the normal stack does not know it. Before the first start: python -m scripts.make_llm_env.",
        "Two jobs, both off the decision path. decisions/case_reason_worker.py stores why an account got its score. "
        "decisions/case_copilot_worker.py then has the model write the text. Both take their work from the database, "
        "so a restart goes on where it stopped.",
        "The model cannot write a number or a name. It writes words and places such as {score}; our code fills in the "
        "stored values, reads each one a second time and compares. A text with one wrong value is never shown.",
        "The explanation belongs to the decision and is stored once. Newer scores stand apart as 'since then'.",
        "Reasons are only given when they can be proven (A-083 c). Otherwise the text says so.",
        "The model sees no values and may only use the words of config/fact_words.yaml (A-084). A new sentence needs "
        "an entry in SENTENCES of decisions/copilot_facts.py and its words there.",
        "Level 27 reuses llm/: write_grounded in llm/grounded_writer.py is the way in. It needs a prompt, a list of "
        "facts and a function that reads a value again.",
        "Laptop results: py -3.12 -m scripts.laptop_run_level25 --stop-other-projects writes reports/copilot/. The "
        "owner then fills in reports/copilot/review.md.",
        "Langfuse 2 gets no security updates. Its port must stay on 127.0.0.1.",
        "The part 25u and 22u evidence names the machine it was recorded on. It needs Postgres, Node and a browser, "
        "and holds no times.",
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
    23: (
        "py -3.12 -m showcase --level 23",
        "py -3.12 -m showcase --level 23 --part c",
        "py -3.12 -m showcase --level 23 --part d",
        "py -3.12 -m showcase --level 23 --part u",
        "py -3.12 -m evaluation.tracing_time --computer \"author's laptop\" --out reports/level_23/tracing_time.json",
        "py -3.12 -m pytest -q -p no:cacheprovider tests/integration/test_money_traces.py "
        "tests/integration/test_trace_actions.py tests/integration/test_console_traces.py",
        "py -3.12 -m pytest -q -p no:cacheprovider tests/unit/decisions/test_money_trace.py",
        "py -3.12 -m pytest -q -p no:cacheprovider tests/integration/test_live_account_risk.py "
        "tests/integration/test_live_score_equals_day_close.py tests/unit/test_live_risk_store.py "
        "tests/unit/test_level_23_c.py",
    ),
}


def output_path(level: int) -> Path:
    """The handoff file path for one level, for example docs/handoff/level_21.md."""
    return HANDOFF_DIR / f"level_{level:02d}.md"


def config_keys_added(base_ref: str = DEFAULT_BASE_REF, end_ref: str = "HEAD") -> list[str]:
    """The config keys added to core/config.py between the base commit and the end commit."""
    merge_base = subprocess.run(
        ["git", "merge-base", "HEAD", base_ref],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    diff = subprocess.run(
        ["git", "diff", f"{merge_base}..{end_ref}", "--", "core/config.py"],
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
    for key in config_keys_added(LEVEL_BASE_REFS.get(level, DEFAULT_BASE_REF), LEVEL_END_REFS.get(level, "HEAD")):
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
