# File: tests/integration/test_console_cases.py
# Purpose: Prove the case API over real HTTP and a real Postgres schema: the queue and case pages, the write switch,
#          a verdict that writes one label, and an approval that changes one action.

from datetime import datetime, timedelta
from typing import Any

import httpx
import pytest

from core.config import config
from core.event_clock import IST
from decisions.analyst_cases import load_daily_capacity, open_case_for_decision, read_case_queue
from tests.integration.test_analyst_cases import (
    BANK,
    DECIDED_AT,
    FREEZE_NO_ACTION_HARM,
    LIEN_HARM,
    RUN_ID,
    add_transaction,
    approval_task_id,
    freeze_case,
    lien_case,
    open_case,
)
from tests.integration.test_console_endpoints import console_app, env, get  # noqa: F401  (env is a fixture)

pytestmark = pytest.mark.anyio

#: A payment later than every case, so it is the newest event of the run.
NEWEST: datetime = DECIDED_AT + timedelta(hours=7)
BASE: str = f"/v1/console/{BANK}"


@pytest.fixture
def writes_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Switches the console writes on for one test."""
    monkeypatch.setattr(config, "console_writes_enabled", True)


async def post(path: str, body: dict[str, Any] | None = None, **options: Any) -> httpx.Response:
    """Sends one unsigned POST to the console app, as JSON unless other content is given."""
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=console_app), base_url="http://test") as client:
        if body is not None:
            return await client.post(path, json=body)
        return await client.post(path, **options)


async def test_the_queue_page_equals_the_queue(env: dict[str, Any]) -> None:  # noqa: F811
    """Order, harms and totals come from read_case_queue; the newest run is shown when none is named."""
    connection = env["connection"]
    empty = await get(env, f"{BASE}/cases")
    assert empty.status_code == 200
    assert empty.json() == {
        "bank_id": BANK, "run_id": None, "capacity": load_daily_capacity(), "total_open": 0, "overflow_count": 0,
        "overflow_harm_paise": 0, "items": [],
    }

    await open_case(connection, lien_case())
    await open_case(connection, freeze_case())
    body = (await get(env, f"{BASE}/cases")).json()

    queue = await read_case_queue(connection, BANK, RUN_ID, load_daily_capacity(), 50)
    assert body["run_id"] == RUN_ID
    assert [item["waiting_harm_paise"] for item in body["items"]] == [FREEZE_NO_ACTION_HARM, LIEN_HARM]
    assert [item["case_id"] for item in body["items"]] == [case.case_id for case in queue.cases]
    assert [item["rank"] for item in body["items"]] == [1, 2]
    assert body["total_open"] == 2
    assert body["items"][0]["opened_at"] == DECIDED_AT.astimezone(IST).isoformat()
    assert (await get(env, "/v1/console/bank_1/cases")).json()["run_id"] is None
    assert (await get(env, f"{BASE}/cases?run_id=ffffffffffffffff")).json()["items"] == []


async def test_overflow_is_reported_beyond_the_capacity(env, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """With room for one case a day, the second is marked and its harm is the overflow, even when not listed."""
    await open_case(env["connection"], lien_case())
    await open_case(env["connection"], freeze_case())
    monkeypatch.setattr("api.v1.console_cases.load_daily_capacity", lambda: 1)

    body = (await get(env, f"{BASE}/cases")).json()
    assert [item["over_capacity"] for item in body["items"]] == [False, True]
    short = (await get(env, f"{BASE}/cases?limit=1")).json()
    assert len(short["items"]) == 1
    assert (short["total_open"], short["overflow_count"], short["overflow_harm_paise"]) == (2, 1, LIEN_HARM)


async def test_the_case_page_shows_the_stored_decision(env: dict[str, Any]) -> None:  # noqa: F811
    connection = env["connection"]
    case_id = await open_case(connection, freeze_case())

    body = (await get(env, f"{BASE}/cases/{case_id}")).json()

    assert (body["status"], body["run_id"], body["account_id"]) == ("open", RUN_ID, "acc-freeze")
    assert (body["closed_at"], body["verdict"], body["reason"], body["reviewer"]) == (None, None, None, None)
    assert body["decision"]["case_id"] == "case-freeze"
    assert body["decision"]["chosen_action"] == "full_account_freeze"
    assert len(body["decision"]["candidates"]) == 8
    assert body["decision"]["reasons"]
    assert [action["status"] for action in body["actions"]] == ["pending_approval"]
    assert body["approval_tasks"] == [
        {"task_id": await approval_task_id(connection), "action_id": body["actions"][0]["action_id"], "status": "open"}
    ]
    assert body["verdict_choices"] == ["fraud", "not_fraud"]
    assert body["can_decide"] is False
    for path in (f"/v1/console/bank_1/cases/{case_id}", f"{BASE}/cases/999999"):
        missing = await get(env, path)
        assert (missing.status_code, missing.json()["error"]["code"]) == (404, "case_not_found")


async def test_writes_are_refused_while_switched_off(env: dict[str, Any]) -> None:  # noqa: F811
    connection = env["connection"]
    case_id = await open_case(connection, freeze_case())
    task_id = await approval_task_id(connection)

    verdict = await post(f"{BASE}/cases/{case_id}/decision", {"verdict": "fraud", "reason": "r"})
    approval = await post(f"{BASE}/approvals/{task_id}/decision", {"decision": "approve", "reason": "r"})

    for response in (verdict, approval):
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "console_writes_disabled"
        assert "CONSOLE_WRITES_ENABLED" in response.json()["error"]["message"]
    assert await connection.fetchval("SELECT status FROM analyst_cases") == "open"
    assert await connection.fetchval("SELECT status FROM approval_tasks") == "open"
    assert await connection.fetchval("SELECT count(*) FROM labels") == 0


async def test_a_verdict_closes_the_case_with_one_label_at_event_time(env, writes_on) -> None:  # noqa: F811
    """The verdict carries the newest event time of the run, not today's date, and cannot be given twice."""
    connection = env["connection"]
    case_id = await open_case(connection, lien_case())
    await add_transaction(connection, f"{RUN_ID}-000001", NEWEST)
    assert (await get(env, f"{BASE}/cases/{case_id}")).json()["can_decide"] is True
    path = f"{BASE}/cases/{case_id}/decision"

    first = await post(path, {"verdict": "not_fraud", "reason": "  Salary account  "})
    second = await post(path, {"verdict": "fraud", "reason": "Changed my mind"})

    assert first.status_code == 200
    body = first.json()
    assert (body["status"], body["verdict"], body["reason"]) == ("closed", "not_fraud", "Salary account")
    assert (body["reviewer"], body["can_decide"]) == ("person", False)
    assert body["closed_at"] == NEWEST.astimezone(IST).isoformat()
    assert [(label["source"], label["verdict"]) for label in body["labels"]] == [("analyst", "not_fraud")]
    assert [action["status"] for action in body["actions"]] == ["active"]
    assert (second.status_code, second.json()["error"]["code"]) == (409, "case_already_decided")
    [label] = await connection.fetch("SELECT verdict, arrival_time, via FROM labels")
    assert tuple(label) == ("not_fraud", NEWEST, "person")


async def test_bad_verdict_requests_write_nothing(env, writes_on) -> None:  # noqa: F811
    connection = env["connection"]
    case_id = await open_case(connection, lien_case())
    path = f"{BASE}/cases/{case_id}/decision"

    for body in (
        {"verdict": "fraud", "reason": "   "},
        {"verdict": "fraud", "reason": "a\x00b"},
        {"verdict": "fraud", "reason": "x" * 1001},
        {"verdict": "maybe", "reason": "r"},
        {"verdict": "fraud"},
    ):
        assert (await post(path, body)).status_code == 422, body
    raw = b'{"verdict": "fraud", "reason": "r"}'
    assert (await post(path, content=raw)).status_code == 415
    assert (await post(path, content=raw, headers={"content-type": "text/plain"})).status_code in (415, 422)
    other = await post(f"/v1/console/bank_1/cases/{case_id}/decision", {"verdict": "fraud", "reason": "r"})
    assert (other.status_code, other.json()["error"]["code"]) == (404, "case_not_found")
    assert await connection.fetchval("SELECT status FROM analyst_cases") == "open"
    assert await connection.fetchval("SELECT count(*) FROM labels") == 0


async def test_a_run_id_that_cannot_name_a_label_is_a_conflict(env, writes_on) -> None:  # noqa: F811
    from decisions.action_chooser import choose_action
    from decisions.action_store import save_action_choice
    from tests.integration.test_analyst_cases import COSTS, COSTS_SHA256

    connection = env["connection"]
    case = lien_case()
    decision_id = await save_action_choice(
        connection, "run-1", case, choose_action(case, COSTS), DECIDED_AT, COSTS_SHA256
    )
    case_id = await open_case_for_decision(connection, decision_id)

    response = await post(f"{BASE}/cases/{case_id}/decision", {"verdict": "fraud", "reason": "r"})

    assert (response.status_code, response.json()["error"]["code"]) == (409, "case_run_invalid")
    assert await connection.fetchval("SELECT status FROM analyst_cases") == "open"


@pytest.mark.parametrize(
    ("answer", "task_status", "action_status"),
    [("approve", "approved", "active"), ("reject", "rejected", "rejected")],
)
async def test_an_approval_answer_changes_the_action_and_writes_no_label(
    env, writes_on, answer: str, task_status: str, action_status: str,  # noqa: F811
) -> None:
    connection = env["connection"]
    await open_case(connection, freeze_case())
    await add_transaction(connection, f"{RUN_ID}-000001", NEWEST)
    task_id = await approval_task_id(connection)
    path = f"{BASE}/approvals/{task_id}/decision"

    other = await post(f"/v1/console/bank_1/approvals/{task_id}/decision", {"decision": answer, "reason": "r"})
    assert (other.status_code, other.json()["error"]["code"]) == (404, "approval_task_not_found")
    first = await post(path, {"decision": answer, "reason": "Three complaints"})
    second = await post(path, {"decision": answer, "reason": "Again"})

    assert first.status_code == 200
    body = first.json()
    assert (body["status"], body["action_status"]) == (task_status, action_status)
    assert body["resolved_at"] == NEWEST.astimezone(IST).isoformat()
    assert (second.status_code, second.json()["error"]["code"]) == (409, "approval_already_decided")
    task = await connection.fetchrow("SELECT status, reason, reviewer FROM approval_tasks")
    assert tuple(task) == (task_status, "Three complaints", "person")
    assert await connection.fetchval("SELECT status FROM actions") == action_status
    assert await connection.fetchval("SELECT count(*) FROM labels") == 0
    assert await connection.fetchval("SELECT status FROM analyst_cases") == "open"
