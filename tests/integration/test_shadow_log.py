# File: tests/integration/test_shadow_log.py
# Purpose: Prove that shadow_log shows each decision once, completes it when a label arrives, hides other banks'
#          rows, and adds no statement to the decision path.

import re
from datetime import datetime, timedelta, timezone
from typing import Any

import asyncpg
import fakeredis
import orjson
import pytest

from api.v1.bank_scope import bank_scoped_transaction
from api.v1.bank_service import InProcessBankClient
from core.event_clock import IST, ManualClock
from decisions.analyst_cases import decide_case_verdict
from features.label_store import LabelRow, insert_labels, record_label_status_change
from tests.integration.test_analyst_cases import DECIDED_AT, RUN_ID, lien_case, open_case
from tests.integration.test_console_endpoints import (
    create_pool_on_schema,
    env,  # noqa: F401  (a fixture)
    get,
    insert_decision,
    insert_feature_row,
)

pytestmark = pytest.mark.anyio

PAYMENT: str = f"{RUN_ID}-000001"
PAID_AT: datetime = datetime(2026, 9, 10, 10, 0, tzinfo=timezone.utc)


def label(bank_id: str, number: int, verdict: str, arrival: datetime, **changes: Any) -> LabelRow:
    """Builds one complaint label that names PAYMENT unless told otherwise."""
    values: dict[str, Any] = {"source": "complaint", "account_id": "acc-receiver", "payment_ids": (PAYMENT,)}
    values.update(changes)
    return LabelRow(
        run_id=RUN_ID, bank_id=bank_id, label_id=f"{RUN_ID}-L{number}", verdict=verdict, arrival_time=arrival, **values
    )


async def log_rows(connection: asyncpg.Connection, bank_id: str) -> list[asyncpg.Record]:
    """Reads the whole view the way the API does: under the bank role."""
    async with bank_scoped_transaction(connection, bank_id) as scoped:
        rows: list[asyncpg.Record] = await scoped.fetch("SELECT * FROM shadow_log ORDER BY decided_at, reference")
    return rows


async def test_the_view_shows_a_bank_only_its_own_rows(isolated_schema) -> None:
    """Fails when security_invoker is removed: the view would then read both banks' rows as the owner."""
    connection, _ = isolated_schema
    await insert_decision(connection, "bank_0", PAYMENT, event_time=PAID_AT)
    await insert_decision(connection, "bank_1", f"{RUN_ID}-000002", event_time=PAID_AT)
    await open_case(connection, lien_case())

    assert {row["bank_id"] for row in await log_rows(connection, "bank_0")} == {"bank_0"}
    assert [row["reference"] for row in await log_rows(connection, "bank_1")] == [f"{RUN_ID}-000002"]


async def test_a_payment_line_is_completed_by_the_newest_standing_label(isolated_schema) -> None:
    connection, _ = isolated_schema
    await insert_decision(
        connection, "bank_0", PAYMENT, event_time=PAID_AT, decision="hold", decision_path="model",
        score_raw=0.4, score_calibrated=0.8,
    )
    [waiting] = await log_rows(connection, "bank_0")
    assert (waiting["decision_kind"], waiting["run_id"], waiting["answer"]) == ("payment", RUN_ID, "hold")
    assert (waiting["account_id"], waiting["decided_at"], waiting["probability"]) == ("acc_bank0_a", PAID_AT, 0.8)
    assert (waiting["feature_status"], waiting["outcome"], waiting["outcome_arrived_at"]) == (None, None, None)

    await insert_feature_row(connection, "bank_0", PAYMENT, None)
    first, second = PAID_AT + timedelta(days=1), PAID_AT + timedelta(days=2)
    await insert_labels(connection, [
        label("bank_0", 1, "fraud", first),
        label("bank_0", 2, "not_fraud", second),
        label("bank_0", 3, "fraud", second + timedelta(days=1), payment_ids=()),
    ])
    [completed] = await log_rows(connection, "bank_0")
    assert completed["feature_status"] == "ok"
    assert (completed["outcome"], completed["outcome_source"]) == ("not_fraud", "complaint")
    assert completed["outcome_arrived_at"] == second

    await record_label_status_change(
        connection, RUN_ID, "bank_0", "complaint", f"{RUN_ID}-L2", "acc-receiver", "revoked", second
    )
    [after_revoke] = await log_rows(connection, "bank_0")
    assert (after_revoke["outcome"], after_revoke["outcome_arrived_at"]) == ("fraud", first)


async def test_the_outcome_stays_empty_when_the_label_belongs_to_another_bank(isolated_schema) -> None:
    connection, _ = isolated_schema
    await insert_decision(connection, "bank_0", PAYMENT, event_time=PAID_AT)
    await insert_labels(connection, [label("bank_1", 1, "fraud", PAID_AT + timedelta(days=1))])

    [row] = await log_rows(connection, "bank_0")

    assert row["outcome"] is None


async def test_an_account_line_ignores_its_own_evidence_and_takes_the_verdict(isolated_schema) -> None:
    """The complaint from before the decision is evidence, not an outcome; the reviewer's verdict is one."""
    connection, _ = isolated_schema
    before = label("bank_0", 1, "fraud", DECIDED_AT - timedelta(hours=1), account_id="acc-lien")
    await insert_labels(connection, [before])
    case_id = await open_case(connection, lien_case())
    [waiting] = await log_rows(connection, "bank_0")
    assert (waiting["decision_kind"], waiting["reference"]) == ("account", "case-lien")
    assert (waiting["answer"], waiting["outcome"]) == ("lien_on_disputed_amount", None)

    await decide_case_verdict(connection, "bank_0", case_id, "not_fraud", "Salary", "person", DECIDED_AT)

    [completed] = await log_rows(connection, "bank_0")
    assert (completed["outcome"], completed["outcome_source"]) == ("not_fraud", "analyst")


async def test_the_endpoint_filters_and_counts(env: dict[str, Any]) -> None:  # noqa: F811
    connection = env["connection"]
    await insert_decision(connection, "bank_0", PAYMENT, event_time=PAID_AT)
    await insert_decision(connection, "bank_0", f"{RUN_ID}-000002", event_time=PAID_AT + timedelta(minutes=1))
    await open_case(connection, lien_case())
    await insert_labels(connection, [label("bank_0", 1, "fraud", PAID_AT + timedelta(days=1))])
    base = "/v1/console/bank_0/shadow-log"

    page = (await get(env, f"{base}?limit=1")).json()
    assert (page["total"], page["with_outcome"], page["truncated"]) == (3, 1, True)
    assert [item["reference"] for item in page["items"]] == ["case-lien"]
    known = (await get(env, f"{base}?has_outcome=true")).json()
    assert [(item["reference"], item["outcome"]) for item in known["items"]] == [(PAYMENT, "fraud")]
    assert known["items"][0]["decided_at"] == PAID_AT.astimezone(IST).isoformat()
    waiting = (await get(env, f"{base}?has_outcome=false&kind=payment")).json()
    assert [item["reference"] for item in waiting["items"]] == [f"{RUN_ID}-000002"]
    empty = (await get(env, "/v1/console/bank_1/shadow-log")).json()
    assert empty == {"bank_id": "bank_1", "total": 0, "with_outcome": 0, "truncated": False, "items": []}


async def test_the_decision_path_sends_the_same_statements_without_the_view(isolated_schema) -> None:
    """One decision is made with the view in place and one after it is dropped; the SQL sent is identical."""
    connection, schema_name = isolated_schema
    now = datetime.now(timezone.utc)
    pool = await create_pool_on_schema(schema_name)
    statements: list[str] = []
    try:
        # The pool holds one connection and hands the same one out again, so its logger sees every decision.
        pooled = await pool.acquire()
        pooled.add_query_logger(lambda record: statements.append(record.query))
        await pool.release(pooled)

        async def decide(number: int) -> list[str]:
            """Makes one decision with feature logging on and returns the statements it sent."""
            statements.clear()
            client = InProcessBankClient(
                pool, "bank_0", ManualClock(now), redis_client=fakeredis.FakeRedis(),
                decision_clock=ManualClock(now), decision_feature_logging=True,
            )
            body = {
                "payment_id": f"{RUN_ID}-{number:06d}", "sender_account_id": "acc-1", "receiver_bank_id": "bank_1",
                "receiver_vpa": "x@bank1", "amount_paise": 1000, "event_time": now.astimezone(IST).isoformat(),
                "channel": "upi_app", "payee_type": "person",
            }
            outcome = await client.post("/v1/decisions", orjson.dumps(body), f"key-{number}")
            assert outcome.status == 200
            # asyncpg numbers its savepoints upwards for as long as the connection lives, so only the number differs.
            return [re.sub(r"__asyncpg_savepoint_\w+?__", "savepoint", statement) for statement in statements]

        with_view = await decide(1)
        await connection.execute("DROP VIEW shadow_log")
        without_view = await decide(2)
    finally:
        await pool.close()

    assert any("INSERT INTO bank_decision_requests" in statement for statement in with_view)
    assert any("feature_log" in statement for statement in with_view)
    assert with_view == without_view
    assert not any("shadow_log" in statement for statement in with_view)
