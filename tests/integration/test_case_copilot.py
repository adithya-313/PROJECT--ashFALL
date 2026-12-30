# File: tests/integration/test_case_copilot.py
# Purpose: Level 25a: an explanation shows only stored values of its own decision, and says what is not known.
"""
Real Postgres, real traces between three banks, the real chooser and store. The language model is played by a small
function that reads the facts it is offered and answers as the test wants, so every way it can fail is tried.
"""

import contextlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
from typing import Any

import asyncpg
import httpx
import pytest

from core.config_validator import load_yaml
from decisions import case_copilot_worker
from decisions.action_config import load_decision_costs
from decisions.case_copilot import Copilot, explain_case, explain_new_cases
from decisions.case_copilot_worker import PROMPT_NAME, PROMPT_VERSION, explain_all_banks, main, tracing
from decisions.case_reasons import load_case_reasons_config
from decisions.copilot_facts import FACT_WORDS_PATH, REASON_NAMES, _reason_fact, read_case_sheets
from decisions.mule_account_model import account_model_feature_names
from decisions.trace_store import bank_session
from features.live_risk_store import write_live_risk
from features.payee_risk_store import AccountRisk
from llm.client import LlmClient, LlmUnavailable
from llm.facts import WRITERS, FactSheet
from llm.prompts import load_prompt
from llm.settings import load_llm_settings
from llm.structured_output import parse_sentences
from showcase.level_23_banks import RUN, START, Banks
from showcase.level_25_checks import played_answer
from tests.integration.test_trace_actions import banks as banks
from tests.integration.test_trace_actions import sita
from tests.unit.llm_layer.support import reply

# ruff: noqa: F811  (pytest finds the imported fixture "banks" by the name of the argument)
pytestmark = pytest.mark.anyio

FACTS = {"distinct_payers_24h": 18, "account_age_days": 3, "sim_swapped": 1, "hops_to_complained_account": None}
REASONS = ["distinct_payers_24h", "sim_swapped", "hops_to_complained_account"]
Server = Callable[[httpx.Request], Any]


def dutiful(request: httpx.Request) -> httpx.Response:
    """A model that follows the form."""
    return httpx.Response(200, json=reply(played_answer(request)))


def copilot(server: Server = dutiful) -> Copilot:
    """The copilot with the real prompt and settings, and a played model."""
    http = httpx.AsyncClient(transport=httpx.MockTransport(server), base_url="http://llm")
    settings = load_llm_settings()
    return Copilot(LlmClient(http, settings), settings, load_prompt(PROMPT_NAME, PROMPT_VERSION))


async def cases_with_reasons(banks: Banks, verified: bool = True) -> dict[str, int]:
    """Runs the story of Sita, stores reasons for its three cases, and returns account -> case id."""
    await sita(banks)
    await banks.settle()
    rows = await banks.rows("SELECT id, bank_id, run_id, account_id FROM analyst_cases ORDER BY id")
    reasons = [{"feature": name, "code": "X", "value": FACTS[name], "contribution": 1.0} for name in REASONS]
    for row in rows:
        await banks.owner.execute(
            "INSERT INTO case_reasons (case_id, run_id, bank_id, account_id, status, problem, checked_against, "
            "recomputed_score, model_sha256, reasons, facts) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, repeat('0', 64), "
            "$9::jsonb, $10::jsonb)",
            row["id"], row["run_id"], row["bank_id"], row["account_id"], "verified" if verified else "not_verified",
            None if verified else "other score", "raw_score" if verified else None, 0.9 if verified else None,
            json.dumps(reasons if verified else []), json.dumps(FACTS) if verified else None,
        )
    return {row["account_id"]: row["id"] for row in rows}


async def stored(banks: Banks, case_id: int) -> dict[str, Any]:
    """The stored explanation, with its JSON read and its texts joined."""
    [row] = await banks.rows(f"SELECT * FROM case_explanations WHERE case_id = {case_id}")
    for name in ("sentences", "cautions", "claims"):
        row[name] = json.loads(row[name])
    row["text"] = " ".join("".join(piece["text"] for piece in one) for one in row["sentences"])
    row["caution_text"] = " ".join("".join(piece["text"] for piece in one) for one in row["cautions"])
    return row


async def test_an_explanation_shows_the_stored_values_and_each_is_verified(banks: Banks) -> None:
    cases = await cases_with_reasons(banks)
    counts = await explain_new_cases(bank_session(banks.pool, "bank_1"), "bank_1", copilot())
    assert counts == {"grounded": 2}
    row = await stored(banks, cases["mule-1"])
    [decision] = await banks.rows(
        "SELECT d.* FROM decisions d JOIN analyst_cases c ON c.decision_id = d.id "
        f"WHERE c.id = {cases['mule-1']}"
    )
    assert f"{decision['mule_probability'] * 100:.1f}%" in row["text"]
    assert "the number of different payers in the last 24 hours was 18" in row["text"]
    assert "a hold on the disputed amount" in row["text"]
    assert "the score made when the day was closed" in row["text"]
    assert all(claim["verified"] for claim in row["claims"])
    assert (row["prompt_name"], row["prompt_version"], row["model"]) == ("analyst_copilot", 2, "served-model")
    assert (row["prompt_tokens"], row["answer_tokens"]) == (210, 40)
    # Nothing is explained twice, and bank_2's case is not touched with the rights of bank_1.
    assert await explain_new_cases(bank_session(banks.pool, "bank_1"), "bank_1", copilot()) == {}
    assert len(await banks.rows("SELECT 1 AS one FROM case_explanations")) == 2


async def test_the_explanation_keeps_to_the_score_of_its_decision(banks: Banks) -> None:
    """The account gets a newer live score before the explanation is written. The text does not know it."""
    cases = await cases_with_reasons(banks)
    [before] = await banks.rows(f"SELECT mule_probability, risk_scored_at FROM decisions d JOIN analyst_cases c "
                                f"ON c.decision_id = d.id WHERE c.id = {cases['mule-1']}")
    write_live_risk(
        banks.redis, RUN, "bank_1", "mule-1", AccountRisk(START + timedelta(days=2), 0.1234, 0), kept_scores=5
    )
    await explain_new_cases(bank_session(banks.pool, "bank_1"), "bank_1", copilot())
    row = await stored(banks, cases["mule-1"])
    [score] = [claim for claim in row["claims"] if claim["fact"] == "score"]
    [origin] = [claim for claim in row["claims"] if claim["fact"] == "score_origin"]
    assert score["shown"] == f"{before['mule_probability'] * 100:.1f}%"
    assert (score["table"], origin["shown"]) == ("decisions", "the score made when the day was closed")
    assert "12.3" not in row["text"] + row["caution_text"]


async def test_little_evidence_gives_cautious_words_and_no_reasons(banks: Banks) -> None:
    """Unverified reasons, money spent and taken as cash, a cut trace, a silent bank, an unscored account."""
    cases = await cases_with_reasons(banks, verified=False)
    changes = {"shop": 1_000, "cash_out": 2_000, "not_followed": 3_000}
    for kind, paise in changes.items():
        await banks.owner.execute(
            "UPDATE traces SET result = jsonb_set(result, $1::text[], to_jsonb($2::int)) WHERE bank_id = 'bank_1'",
            ["stopped", kind, "fifo_paise"], paise,
        )
    await banks.owner.execute(
        "UPDATE traces SET result = jsonb_set(result, '{actions,proposals,0,skip_reason}', '\"no_prior_day_score\"') "
        "WHERE bank_id = 'bank_1'"
    )
    await banks.owner.execute("UPDATE trace_holds SET status = 'requested', held_paise = NULL, answered_at = NULL")
    await banks.owner.execute(
        "INSERT INTO traces (run_id, bank_id, complaint_id, origin, origin_ref, from_bank_id, seeds, as_of, status, "
        "failure_reason) SELECT run_id, bank_id, complaint_id, 'hold_request', 'other', 'bank_2', seeds, as_of, "
        "'failed', 'rows do not add up' FROM traces WHERE bank_id = 'bank_1'"
    )
    await explain_new_cases(bank_session(banks.pool, "bank_1"), "bank_1", copilot())
    row = await stored(banks, cases["mule-1"])
    assert row["status"] == "grounded"
    assert "payers" not in row["text"], "reasons that are not verified are not given"
    for expected in (
        "The reasons for the score could not be verified, so none are given.",
        "₹10.00 of the disputed money was spent in shops and is not recoverable here.",
        "₹20.00 of the disputed money was taken out as cash and is not recoverable here.",
        "The trace was cut at its limits: ₹30.00 was not followed further.",
        "Accounts that also hold this money but were not judged, because they had no earlier score: 1.",
        "Another bank was asked to hold ₹15,000.00 and has not answered yet.",
        "Another trace of the same complaint failed, so a part of the money's way is not known.",
    ):
        assert expected in row["caution_text"], expected
    assert len([claim for claim in row["claims"] if claim["verified"]]) == len(row["claims"]) == 9


async def test_a_full_picture_needs_no_caution(banks: Banks) -> None:
    cases = await cases_with_reasons(banks)
    async with bank_session(banks.pool, "bank_1")() as connection:
        sheets = await read_case_sheets(connection, "bank_1", cases["mule-1"])
    assert (sheets.cautions, sheets.caution_facts) == ((), None)
    async with bank_session(banks.pool, "bank_2")() as connection:
        with pytest.raises(LookupError):
            await read_case_sheets(connection, "bank_2", cases["mule-1"])


async def test_a_model_that_is_down_stores_nothing_and_the_case_is_tried_again(banks: Banks) -> None:
    cases = await cases_with_reasons(banks)
    session = bank_session(banks.pool, "bank_1")
    with pytest.raises(LlmUnavailable):
        await explain_new_cases(session, "bank_1", copilot(lambda _: httpx.Response(503)))
    assert await banks.rows("SELECT 1 AS one FROM case_explanations") == []
    # The case itself is as it was, and can still be listed and decided.
    assert await banks.rows(f"SELECT status FROM analyst_cases WHERE id = {cases['mule-1']}") == [{"status": "open"}]
    assert await explain_new_cases(session, "bank_1", copilot()) == {"grounded": 2}


@pytest.mark.parametrize(
    "answer",
    [
        {"score": "the score is 92.", "reasons": "x.", "action": "x."},
        {"sentences": ["the account was scored {score}."]},
    ],
)
async def test_a_failed_text_is_kept_for_counting_and_not_asked_again(banks: Banks, answer: dict[str, Any]) -> None:
    cases = await cases_with_reasons(banks)
    session = bank_session(banks.pool, "bank_1")
    server = copilot(lambda _: httpx.Response(200, json=reply(answer)))
    assert await explain_new_cases(session, "bank_1", server) == {"bad_answer": 2}
    row = await stored(banks, cases["mule-1"])
    assert row["problem"] and row["sentences"] == []
    assert await explain_new_cases(session, "bank_1", copilot()) == {}


async def test_the_examples_in_the_prompt_are_real_questions_with_answers_that_pass(banks: Banks) -> None:
    """The model copies the examples. One that no longer fits the facts or the word lists would teach it a mistake."""
    prompt = load_prompt(PROMPT_NAME, PROMPT_VERSION)
    cases = await cases_with_reasons(banks)
    async with bank_session(banks.pool, "bank_1")() as connection:
        sheet = (await read_case_sheets(connection, "bank_1", cases["mule-1"])).for_model
    assert len(prompt.examples) == 3
    for question, answer in prompt.examples:
        named = set(re.findall(r"\{([a-z_]+)\}:", question))
        facts = tuple(fact for fact in sheet.facts if fact.name in named)
        topics = tuple(
            replace(topic, facts=kept) for topic in sheet.topics
            if (kept := tuple(name for name in topic.facts if name in named))
        )
        shorter = FactSheet(facts, topics=topics)
        assert question == shorter.describe_for_model()
        assert parse_sentences(json.loads(answer), shorter)


async def test_a_record_that_changes_while_the_model_writes_is_noticed(banks: Banks) -> None:
    cases = await cases_with_reasons(banks)

    async def change_then_answer(request: httpx.Request) -> httpx.Response:
        await banks.owner.execute(
            "UPDATE case_reasons SET facts = jsonb_set(facts, '{distinct_payers_24h}', '48')"
        )
        return dutiful(request)

    session = bank_session(banks.pool, "bank_1")
    assert await explain_case(session, "bank_1", cases["mule-1"], copilot(change_then_answer)) == "not_grounded"
    assert (await stored(banks, cases["mule-1"]))["problem"] == "not the stored value: reason_a"


async def test_no_transaction_is_open_while_the_model_writes(banks: Banks) -> None:
    cases = await cases_with_reasons(banks)
    open_transactions: list[int] = []

    async def look_then_answer(request: httpx.Request) -> httpx.Response:
        open_transactions.append(await banks.owner.fetchval(
            "SELECT count(*) FROM pg_stat_activity WHERE state LIKE 'idle in transaction%' "
            "AND datname = current_database()"
        ))
        return dutiful(request)

    await explain_case(bank_session(banks.pool, "bank_1"), "bank_1", cases["mule-1"], copilot(look_then_answer))
    assert open_transactions == [0]


async def test_a_round_ends_early_only_when_the_model_is_down(banks: Banks) -> None:
    await cases_with_reasons(banks)
    calls: list[int] = []

    def down(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(503)

    assert await explain_all_banks(banks.pool, ["bank_1", "bank_2"], copilot(down)) == 0
    assert len(calls) == 1, "the other bank would only wait for the same server"
    # An unknown bank is refused by its transaction. The others still get their explanations.
    assert await explain_all_banks(banks.pool, ["no_such_bank", "bank_1", "bank_2"], copilot()) == 3


async def test_the_copilot_rests_after_every_explanation(banks: Banks) -> None:
    """Its speed limit. Without it, a rush of cases would keep the model busy and slow the decisions down."""
    await cases_with_reasons(banks)
    answered: list[float] = []

    def server(request: httpx.Request) -> httpx.Response:
        answered.append(time.monotonic())
        return dutiful(request)

    resting = replace(copilot(server), rest_seconds=0.2)
    assert await explain_all_banks(banks.pool, ["bank_1", "bank_2"], resting) == 3
    pauses = [later - earlier for earlier, later in zip(answered, answered[1:], strict=False)]
    # The third case belongs to the other bank, so the rest also holds between banks. (A sleep can end a bit early.)
    assert len(pauses) == 2 and min(pauses) > 0.19


async def test_the_process_works_with_the_rest_from_the_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    class Seen(Exception):
        """Ends the endless loop of the process."""

    async def look(_pool: Any, _banks: Any, used: Copilot) -> int:
        assert used.rest_seconds == load_llm_settings().rest_seconds >= 1
        raise Seen

    monkeypatch.setenv("LLM_URL", "http://llm")
    monkeypatch.setattr(case_copilot_worker, "explain_all_banks", look)
    monkeypatch.setattr(case_copilot_worker.asyncpg, "create_pool", lambda *_, **__: contextlib.nullcontext())
    with pytest.raises(Seen):
        await main()


async def test_without_an_address_the_copilot_does_not_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_URL", raising=False)
    with pytest.raises(RuntimeError, match="LLM_URL"):
        await main()


async def test_explanations_go_on_when_langfuse_is_not_there(banks: Banks, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real tracer and sink, pointed at a port where nothing listens."""
    await cases_with_reasons(banks)
    settings = load_llm_settings()
    async with tracing(settings) as nothing:
        assert nothing is None, "without an address nothing is recorded"
    monkeypatch.setenv("LANGFUSE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "p")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "s")
    async with tracing(settings) as tracer:
        assert tracer is not None
        traced = replace(copilot(), tracer=tracer)
        assert await explain_new_cases(bank_session(banks.pool, "bank_1"), "bank_1", traced) == {"grounded": 2}
    assert (tracer.sent, tracer.lost) == (0, 2)


async def test_nobody_can_change_an_explanation_or_see_another_banks(banks: Banks) -> None:
    await cases_with_reasons(banks)
    await explain_new_cases(bank_session(banks.pool, "bank_1"), "bank_1", copilot())
    async with bank_session(banks.pool, "bank_2")() as connection:
        assert await connection.fetchval("SELECT count(*) FROM case_explanations") == 0
    with pytest.raises(asyncpg.InsufficientPrivilegeError):
        async with bank_session(banks.pool, "bank_1")() as connection:
            await connection.execute("UPDATE case_explanations SET problem = 'x'")


def test_every_fact_of_the_model_and_every_action_has_words() -> None:
    words = load_yaml(FACT_WORDS_PATH)
    assert set(words["facts"]) == set(account_model_feature_names())
    assert {entry["kind"] for entry in words["facts"].values()} <= set(WRITERS)
    acting = set(load_decision_costs().actions) - {"no_action"}
    assert set(words["actions"]) == acting
    assert load_case_reasons_config().reasons_per_case <= len(REASON_NAMES), "a stored reason would be left out"


@pytest.mark.parametrize("feature", account_model_feature_names())
def test_every_fact_can_be_shown_known_and_unknown(feature: str) -> None:
    words = load_yaml(FACT_WORDS_PATH)["facts"]
    assert _reason_fact("reason_a", feature, None, 1, words).shown.endswith(" was not known")
    shown = _reason_fact("reason_a", feature, 1, 1, words).shown
    assert re.search(r" was (\S.*)$", shown), shown
    assert "{" not in shown
