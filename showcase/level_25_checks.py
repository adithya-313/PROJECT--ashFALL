# File: showcase/level_25_checks.py
# Purpose: The six checks of Level 25. showcase/level_25.py says what each one proves.
"""
How a report is judged
    The evaluation writes the check of every single explanation. The checks here add them up again with the same
    function instead of trusting the summary in the file, so an edited summary does not help.

The played model
    dutiful_model uses every fact it is told to use, once. It stands for a model that does its job; the tests of the
    level try the ones that do not.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx

from benchmarks.copilot_busy_decisions import PACED, judge_busy
from benchmarks.copilot_soak import judge
from benchmarks.decision_latency import load_latency_budget
from benchmarks.load_run import load_plan
from core.config_validator import load_yaml
from decisions.case_copilot import Copilot, explain_new_cases
from decisions.case_copilot_worker import PROMPT_NAME, PROMPT_VERSION
from decisions.trace_store import bank_session
from evaluation.copilot_scoring import Checked, summarize
from evaluation.copilot_template import count_votes
from features.live_risk_store import write_live_risk
from features.payee_risk_store import AccountRisk
from llm.client import LlmClient
from llm.langfuse_sink import LangfuseSink
from llm.prompts import load_prompt
from llm.settings import load_llm_settings
from llm.tracing import Tracer
from showcase.framework import CheckOutcome
from showcase.level_23_banks import RUN, START, Banks, sita_books
from showcase.level_23_checks import empty_banks, load_all, require

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
REPORT_DIR = REPO_ROOT / "reports" / "copilot"
CONFIG_PATH = REPO_ROOT / "config" / "copilot_evaluation.yaml"
BANK, MULE = "bank_1", "mule-1"
FACTS = {"distinct_payers_24h": 18, "account_age_days": 3}


# ---------------------------------------------------------------------------------------------------------------------
# Reports of the real model
# ---------------------------------------------------------------------------------------------------------------------


def read_report(name: str) -> Any:
    """Reads one file of reports/copilot. A missing one fails the check with the reason."""
    path = REPORT_DIR / name
    require(path.is_file(), f"reports/copilot/{name} does not exist; it is written on the laptop")
    text = path.read_text(encoding="utf-8")
    return text if name.endswith(".md") else json.loads(text)


def setting(name: str) -> Any:
    """One value of config/copilot_evaluation.yaml."""
    return load_yaml(CONFIG_PATH)[name]["value"]


def read_checks() -> list[Checked]:
    """The check of every explanation, as the evaluation wrote it."""
    rows = read_report("evaluation.json")["checks"]
    return [Checked(**{**row, "wrong": tuple(row["wrong"]), "invented": tuple(row["invented"])}) for row in rows]


async def check_five_texts(workspace: Any) -> CheckOutcome:
    """25-1: the first five texts that may be shown, with the result of both checks."""
    del workspace
    # Both files are written in the same order, one entry per explanation.
    pairs = list(zip(read_checks(), read_report("texts.json"), strict=True))
    good = [
        (check, text) for check, text in pairs
        if check.status == "grounded" and not check.wrong and not check.invented and check.values > 0
    ][:5]
    require(len(good) == 5, f"only {len(good)} texts passed both checks")
    values = sum(check.values for check, _ in good)
    return CheckOutcome(
        f"5 texts, {values} values, all verified",
        {text["case_id"]: {"text": text["copilot"], "values": check.values} for check, text in good},
    )


async def check_evaluation(workspace: Any) -> CheckOutcome:
    """25-2: the numbers over all explanations, added up again, and the votes of the reader."""
    del workspace
    summary = summarize(read_checks(), setting("explanations_wanted"))
    require(not summary["problems"], "; ".join(summary["problems"]))
    worlds = [world for world in read_report("evaluation.json")["worlds"] if world["explanations"] > 0]
    require(len(worlds) >= 2, f"the cases come from {len(worlds)} world, several are needed")
    votes = count_votes(read_report("review.md"), read_report("review_key.json"))
    require(votes["open"] == 0, f"{votes['open']} of the texts have not been read yet")
    require(sum(votes.values()) == setting("review_count"), f"{sum(votes.values())} pairs were read")
    # Ground rule 9: a model that is no better than fixed sentences is reported as such, not hidden.
    better = votes["copilot"] > votes["template"]
    words = "better than" if better else "NOT better than"
    return CheckOutcome(
        f"{summary['explanations']} explanations, {summary['grounding_rate']:.1%} may be shown, 0 invented; read as "
        f"{words} the fixed text ({votes['copilot']} to {votes['template']})",
        {"summary": summary, "votes": votes, "worlds": worlds},
    )


async def check_soak(workspace: Any) -> CheckOutcome:
    """25-6: time, energy and memory of ten minutes of explanations, and the decisions beside a busy model."""
    del workspace
    report = read_report("soak.json")
    require(report["minutes"] >= setting("soak_minutes"), f"the soak ran for {report['minutes']} minutes only")
    result = judge(report["raw"], setting("largest_memory_growth_mb"))
    require(not result["problems"], "; ".join(result["problems"]))
    beside = read_report("busy_decisions.json")
    problems = judge_busy(beside["raw"], float(load_latency_budget()["max_ms"]), load_plan()[2])
    require(not problems, "; ".join(problems))
    parts = [step for step in beside["raw"][PACED].values() if "p99_ms" in step]
    slowest = max(step["p99_ms"] for step in parts)
    seconds = result["answer_seconds"]
    return CheckOutcome(
        f"p50 {seconds['p50']:.2f} s, p95 {seconds['p95']:.2f} s, {result['energy_wh_per_answer']:.4f} Wh each, "
        f"memory {result['memory_growth_mb']:+.0f} MB; decisions beside the copilot p99 {slowest} ms",
        {**result, "machine": report["machine"], "model": report["model"], "decisions": beside["raw"]},
    )


# ---------------------------------------------------------------------------------------------------------------------
# The real code with a played model
# ---------------------------------------------------------------------------------------------------------------------


def played_answer(request: httpx.Request) -> dict[str, str]:
    """
    The answer of a model that follows the form it was sent: for each sentence the first word of its list, the facts in
    order, and a full stop. Example: "account {action}."
    """
    form = json.loads(request.content)["response_format"]["json_schema"]["schema"]["properties"]
    answer = {}
    for topic, rule in form.items():
        word = rule["pattern"].removeprefix("^((").split("|")[0]
        places = re.findall(r"\\\{([a-z_]+)\\\}", rule["pattern"])
        answer[topic] = f"{word} {' '.join(f'{{{name}}}' for name in places)}."
    return answer


def dutiful_model(request: httpx.Request) -> httpx.Response:
    """Answers like an LLM server whose model follows the form."""
    text = json.dumps(played_answer(request))
    return httpx.Response(200, json={
        "model": "played", "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        "choices": [{"finish_reason": "stop", "message": {"content": text}}],
    })


def played_copilot() -> Copilot:
    """The copilot with its real prompt and settings and the played model."""
    http = httpx.AsyncClient(transport=httpx.MockTransport(dutiful_model), base_url="http://llm")
    settings = load_llm_settings()
    return Copilot(LlmClient(http, settings), settings, load_prompt(PROMPT_NAME, PROMPT_VERSION))


@asynccontextmanager
async def settled_banks(workspace: Any, *, verified: bool, live_mule: bool = False) -> AsyncIterator[Banks]:
    """
    Three banks after Sita's stolen money was traced and held, with stored reasons for the cases that were opened.

    verified: Whether the reasons could be proven. live_mule: The first mule then has a live score that is newer than
    its day-close score, so the decision uses it.
    """
    async with empty_banks(workspace) as banks:
        await load_all(banks, sita_books())
        if live_mule:
            banks.desk = replace(banks.desk, live_scores=True)
            write_live_risk(banks.redis, RUN, BANK, MULE, AccountRisk(START, 0.875, 0), kept_scores=5)
        await banks.complain()
        await banks.settle()
        reasons = [{"feature": "distinct_payers_24h", "code": "INFLOW", "value": 18, "contribution": 1.0}]
        await banks.owner.execute(
            "INSERT INTO case_reasons (case_id, run_id, bank_id, account_id, status, problem, checked_against, "
            "recomputed_score, model_sha256, reasons, facts) SELECT id, run_id, bank_id, account_id, $1::text, "
            "$2::text, $3::text, $4::float8, repeat('0', 64), $5::jsonb, $6::jsonb FROM analyst_cases",
            "verified" if verified else "not_verified", None if verified else "the facts changed",
            "raw_score" if verified else None, (0.875 if live_mule else 0.9) if verified else None,
            json.dumps(reasons if verified else []), json.dumps(FACTS) if verified else None,
        )
        yield banks


async def explained_mule(banks: Banks) -> dict[str, Any]:
    """The stored explanation of the first mule's case: its status, its text and its cautions."""
    [row] = await banks.rows(
        f"SELECT e.status, e.sentences, e.cautions, e.claims, d.mule_probability, d.risk_source "
        f"FROM case_explanations e JOIN analyst_cases c ON c.id = e.case_id JOIN decisions d ON d.id = c.decision_id "
        f"WHERE c.account_id = '{MULE}'"
    )
    for name in ("sentences", "cautions"):
        row[name] = " ".join("".join(piece["text"] for piece in one) for one in json.loads(row[name]))
    row["claims"] = json.loads(row["claims"])
    return row


async def lose_evidence(banks: Banks) -> None:
    """Lets the trace end with Rs 2,000 taken as cash, and takes back every answer another bank gave."""
    await banks.owner.execute(
        "UPDATE traces SET result = jsonb_set(result, ARRAY['stopped', 'cash_out', (result->>'hold_rule') || "
        "'_paise'], '200000') WHERE bank_id = $1", BANK,
    )
    await banks.owner.execute("UPDATE trace_holds SET status = 'requested', held_paise = NULL, answered_at = NULL")


async def check_little_evidence(workspace: Any) -> CheckOutcome:
    """25-3: unproven reasons, money taken as cash and a silent bank are said; no reason is given."""
    async with settled_banks(workspace, verified=False) as banks:
        await lose_evidence(banks)
        await explain_new_cases(bank_session(banks.pool, BANK), BANK, played_copilot())
        row = await explained_mule(banks)
    require(row["status"] == "grounded", f"the text is {row['status']}")
    require("payers" not in row["sentences"], "a reason that was not verified is quoted")
    expected = (
        "could not be verified", "₹2,000.00 of the disputed money was taken out as cash", "has not answered yet",
    )
    for words in expected:
        require(words in row["cautions"], f"the text does not say: {words}")
    return CheckOutcome("no reasons given, 3 cautions said", {"text": row["sentences"], "cautions": row["cautions"]})


async def check_live_score(workspace: Any) -> CheckOutcome:
    """25-4: the decision's live score is explained, although a newer one exists before the text is written."""
    async with settled_banks(workspace, verified=True, live_mule=True) as banks:
        newer = AccountRisk(START + timedelta(days=2), 0.1234, 0)
        write_live_risk(banks.redis, RUN, BANK, MULE, newer, kept_scores=5)
        await explain_new_cases(bank_session(banks.pool, BANK), BANK, played_copilot())
        row = await explained_mule(banks)
    require(row["risk_source"] == "live", f"the decision used a {row['risk_source']} score, so this proves nothing")
    shown = {claim["fact"]: claim["shown"] for claim in row["claims"]}
    used = f"{row['mule_probability'] * 100:.1f}%"
    require(shown["score"] == used, f"the text says {shown['score']}, the decision used {used}")
    require("live" in shown["score_origin"], f"the text calls it {shown['score_origin']}")
    require("12.3" not in row["sentences"] + row["cautions"], "the newer score is in the text")
    return CheckOutcome(f"{shown['score']}, {shown['score_origin']}, {shown['score_time']}", {"text": row["sentences"]})


async def check_log_is_gone(workspace: Any) -> CheckOutcome:
    """25-5: with nothing at Langfuse's address every case is explained, and the lost records are counted."""
    settings = load_llm_settings()
    async with settled_banks(workspace, verified=True) as banks:
        # Port 9 is reserved for throwing data away; nothing listens there.
        async with httpx.AsyncClient(base_url="http://127.0.0.1:9") as nowhere:
            tracer = Tracer(LangfuseSink(nowhere, "p", "s"), settings)
            tracer.start()
            counts = await explain_new_cases(
                bank_session(banks.pool, BANK), BANK, replace(played_copilot(), tracer=tracer)
            )
            await tracer.stop()
    require(counts == {"grounded": 2}, f"the cases ended as {counts}")
    require((tracer.sent, tracer.lost) == (0, 2), f"{tracer.sent} records sent and {tracer.lost} lost")
    return CheckOutcome("2 cases explained, 2 records lost and counted, no error", {"lost": tracer.lost})
