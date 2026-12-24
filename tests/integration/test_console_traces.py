# File: tests/integration/test_console_traces.py
# Purpose: Prove the money trace routes over real HTTP and a real Postgres schema: every number equals the stored
#          trace, a bank sees only its own traces, unfinished traces show their state and no amounts, and the recovery
#          curve is the committed file.

import json
from typing import Any

import fakeredis
import pytest

from api.v1 import console_traces
from core.config import config
from decisions.trace_store import run_trace
from showcase.level_23_banks import COMPLAINT, RUN, THEFT, Banks, fragile_session, ref, sita_books
from tests.integration.test_console_endpoints import env, get  # noqa: F401  (env is a fixture)

pytestmark = pytest.mark.anyio

SCORES = {"sita": 0.01, "mule-1": 0.9, "mule-2": 0.9, "mule-3": 0.9}


async def sita_traced(env: dict[str, Any]) -> tuple[Banks, int]:  # noqa: F811
    """Sita's story, loaded, complained about and settled."""
    banks = Banks(env["connection"], env["pool"], fakeredis.FakeRedis())
    for book in sita_books():
        await banks.load(book, {account: SCORES[account] for account in book.rows})
    trace_id = await banks.complain()
    await banks.settle()
    return banks, trace_id


async def test_the_list_shows_only_the_banks_own_traces(env: dict[str, Any]) -> None:  # noqa: F811
    """Each bank has its own trace of the one complaint, and another bank's trace id is not found."""
    assert (await get(env, "/v1/console/bank_0/traces")).json() == {
        "bank_id": "bank_0", "total": 0, "truncated": False, "items": [],
    }
    _, trace_id = await sita_traced(env)
    ids = {}
    for bank in ("bank_0", "bank_1", "bank_2"):
        body = (await get(env, f"/v1/console/{bank}/traces?complaint_id={COMPLAINT}")).json()
        assert body["total"] == 1, bank
        ids[bank] = body["items"][0]["trace_id"]
    assert ids["bank_0"] == trace_id
    assert len(set(ids.values())) == 3
    first = (await get(env, "/v1/console/bank_1/traces")).json()["items"][0]
    assert (first["origin"], first["from_bank_id"], first["status"]) == ("hold_request", "bank_0", "complete")
    refused = await get(env, f"/v1/console/bank_1/traces/{trace_id}")
    assert (refused.status_code, refused.json()["error"]["code"]) == (404, "trace_not_found")


async def test_the_list_can_be_narrowed(env: dict[str, Any]) -> None:  # noqa: F811
    """By state, run and by an account the money reached; the total counts what is not listed."""
    banks, _ = await sita_traced(env)
    await banks.complain("bank_1", 120, ref("L000002"), THEFT)

    async def total(query: str) -> int:
        """How many traces of bank_1 match."""
        return int((await get(env, f"/v1/console/bank_1/traces?{query}")).json()["total"])

    assert await total("") == 2
    assert await total("status=running") == 1
    assert await total("account_id=mule-2") == 1
    assert await total(f"account_id=mule-2&run_id={RUN}") == 1
    assert await total("account_id=mule-2&run_id=ffffffffffffffff") == 0
    assert await total("account_id=mule-3") == 0
    page = (await get(env, "/v1/console/bank_1/traces?limit=1")).json()
    assert (len(page["items"]), page["total"], page["truncated"]) == (1, 2, True)
    assert page["items"][0]["status"] == "running", "the newest event comes first"


async def test_the_page_equals_the_stored_trace(env: dict[str, Any]) -> None:  # noqa: F811
    """Hops, accounts, amounts under both rules, liens, candidates, holds and answers are the stored ones."""
    banks, _ = await sita_traced(env)
    trace_id = (await get(env, "/v1/console/bank_1/traces")).json()["items"][0]["trace_id"]
    body = (await get(env, f"/v1/console/bank_1/traces/{trace_id}")).json()
    stored = (await banks.trace("bank_1", trace_id)).result

    assert stored is not None
    assert [(hop["ref"], hop["kind"], hop["traced"]) for hop in body["hops"]] == [
        (hop["ref"], hop["kind"], hop["traced"]) for hop in stored["hops"]
    ]
    assert [(account["rank"], account["account_id"], account["present"]) for account in body["accounts"]] == [
        (account["rank"], account["account_id"], account["present"]) for account in stored["accounts"]
    ]
    assert body["present"] == stored["present"]
    assert body["stopped"] == stored["stopped"]
    assert body["hops"][0]["at"].endswith("+05:30")

    # 12,000 rupees stay with mule-1 and 23,000 with mule-2: the mule's own 2,000 left first.
    held = {proposal["account_id"]: proposal for proposal in body["proposals"]}
    assert {account: proposal["held_paise"] for account, proposal in held.items()} == {
        "mule-1": 1_200_000, "mule-2": 2_300_000,
    }
    assert body["held_here_paise"] == 3_500_000 == body["present"]["fifo_paise"]
    decision = held["mule-1"]["decision"]
    assert decision["chosen_action"] == "lien_on_disputed_amount"
    assert len(decision["candidates"]) > 5
    assert decision["formula_note"] is None
    assert held["mule-1"]["action_status"] == "active"
    assert held["mule-1"]["case_id"] is not None

    # bank_2 could hold 10,000 of the 15,000 rupees; 5,000 were withdrawn at an ATM.
    (hold,) = body["holds"]
    assert (hold["to_bank_id"], hold["status"]) == ("bank_2", "applied")
    assert (hold["requested_paise"], hold["held_paise"]) == (1_500_000, 1_000_000)
    assert body["held_elsewhere_paise"] == 1_000_000
    assert body["answer"] == "applied"


async def test_an_unfinished_trace_has_a_state_and_no_amounts(env: dict[str, Any]) -> None:  # noqa: F811
    """Running, interrupted and failed traces are shown as such, with nothing that looks like a result."""
    banks = Banks(env["connection"], env["pool"], fakeredis.FakeRedis())
    await banks.load(sita_books()[1], {"mule-1": 0.9, "mule-2": 0.9})
    trace_id = await banks.complain("bank_1")
    missing = await banks.complain("bank_1", 60, ref("L000003"), ref("never-sent"))

    async def page(number: int) -> dict[str, Any]:
        """One trace page of bank_1."""
        return dict((await get(env, f"/v1/console/bank_1/traces/{number}")).json())

    running = await page(trace_id)
    assert (running["status"], running["attempts"]) == ("running", 0)
    session, _ = fragile_session(banks, "bank_1", 5)
    await run_trace(session, "bank_1", trace_id, banks.policy, banks.desk.follow_up)
    cut = await page(trace_id)
    assert (cut["status"], cut["attempts"]) == ("interrupted", 1)
    await run_trace(session, "bank_1", missing, banks.policy, banks.desk.follow_up)
    failed = await page(missing)
    assert failed["status"] == "failed"
    assert "never-sent" in failed["failure_reason"]
    for body in (running, cut, failed):
        assert body["present"] is None and body["disputed"] is None and body["stopped"] is None
        assert body["hops"] == [] and body["accounts"] == [] and body["proposals"] == []


async def test_the_recovery_curve_is_the_committed_file(env: dict[str, Any], monkeypatch, tmp_path) -> None:  # noqa: F811
    """The route returns the stored numbers unchanged and names the file when it is missing."""
    body = (await get(env, "/v1/console/recovery")).json()
    assert body == json.loads((console_traces.RECOVERY_DIR / "recovery.json").read_text(encoding="utf-8"))
    assert body["simulated"] is True
    monkeypatch.setattr(console_traces, "RECOVERY_DIR", tmp_path)
    missing = await get(env, "/v1/console/recovery")
    assert missing.status_code == 503
    assert "recovery.json" in missing.text


async def test_the_routes_only_read_and_know_their_banks(env: dict[str, Any]) -> None:  # noqa: F811
    """An unknown bank and a missing trace are 404, whether or not console writes are on."""
    assert config.console_writes_enabled is False
    assert (await get(env, "/v1/console/bank_9/traces")).status_code == 404
    assert (await get(env, "/v1/console/bank_9/traces/1")).status_code == 404
    assert (await get(env, "/v1/console/bank_0/traces/999")).status_code == 404
