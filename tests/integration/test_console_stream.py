# File: tests/integration/test_console_stream.py
# Purpose: Proves the live decision stream and its resume/isolation/keep-alive behaviour.

import asyncio
import time
from datetime import datetime
from typing import Any

import asyncpg
import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import ORJSONResponse

from api.main import include_console_routes, lifespan
from api.v1 import console_stream
from api.v1.console_stream import KEEPALIVE_SECONDS, decision_events
from api.v1.errors import ApiError, handle_api_error, handle_bank_auth_error
from api.v1.request_auth import BankAuthError
from tests.integration.test_console_endpoints import create_pool_on_schema, insert_decision

pytestmark = pytest.mark.anyio

console_app = FastAPI(title="PROJECT-ashFALL", default_response_class=ORJSONResponse, lifespan=lifespan)
include_console_routes(console_app)
console_app.add_exception_handler(ApiError, handle_api_error)  # type: ignore[arg-type]
console_app.add_exception_handler(BankAuthError, handle_bank_auth_error)  # type: ignore[arg-type]


async def _insert_decision_row(connection: asyncpg.Connection, bank_id: str, payment_id: str) -> None:

    from core.event_clock import IST

    await insert_decision(
        connection,
        bank_id,
        payment_id,
        sender_account_id="acc_stream",
        event_time=datetime(2026, 10, 28, 12, 0, 0, tzinfo=IST),
    )


@pytest.fixture
async def env(isolated_schema):
    connection, schema_name = isolated_schema
    pool = await create_pool_on_schema(schema_name)
    saved_pool = getattr(console_app.state, "db_pool", None)
    had_pool = hasattr(console_app.state, "db_pool")
    console_app.state.db_pool = pool
    try:
        yield {"connection": connection, "pool": pool, "schema_name": schema_name}
    finally:
        if had_pool:
            console_app.state.db_pool = saved_pool
        else:
            if hasattr(console_app.state, "db_pool"):
                delattr(console_app.state, "db_pool")
        await pool.close()


def _event_ids(chunks: list[str]) -> list[int]:
    ids: list[int] = []
    for chunk in chunks:
        for line in chunk.splitlines():
            if line.startswith("id: "):
                ids.append(int(line[4:]))
    return ids


async def test_inserted_decision_yielded_once(env: dict[str, Any]) -> None:
    pool = env["pool"]
    connection = env["connection"]
    after_id = await connection.fetchval(
        "SELECT COALESCE(MAX(id), 0) FROM bank_decision_requests WHERE bank_id = $1", "bank_0"
    )
    stop = asyncio.Event()
    events: list[str] = []

    async def run() -> None:
        async for chunk in decision_events(pool, "bank_0", after_id, 0.01, stop):
            if chunk.startswith("id:"):
                events.append(chunk)

    task = asyncio.create_task(run())
    await asyncio.sleep(0.02)
    await _insert_decision_row(connection, "bank_0", "pmt_stream_one")
    await asyncio.sleep(0.08)
    stop.set()
    await asyncio.wait_for(task, timeout=2.0)
    assert len(events) == 1
    assert "pmt_stream_one" in events[0]


async def test_after_id_filters_old_and_resumes_in_order(env: dict[str, Any]) -> None:
    pool = env["pool"]
    connection = env["connection"]
    await _insert_decision_row(connection, "bank_0", "pmt_stream_a")
    await _insert_decision_row(connection, "bank_0", "pmt_stream_b")
    await _insert_decision_row(connection, "bank_0", "pmt_stream_c")
    ids = await connection.fetch("SELECT id FROM bank_decision_requests WHERE bank_id = $1 ORDER BY id ASC", "bank_0")
    id_list = [row["id"] for row in ids]
    assert len(id_list) >= 3

    # Newest as cursor -> no old rows.
    stop = asyncio.Event()
    events: list[str] = []

    async def run_newest() -> None:
        async for chunk in decision_events(pool, "bank_0", id_list[-1], 0.01, stop):
            if chunk.startswith("id:"):
                events.append(chunk)

    task = asyncio.create_task(run_newest())
    await asyncio.sleep(0.05)
    stop.set()
    await asyncio.wait_for(task, timeout=2.0)
    assert events == []

    # Resume from the first id -> only newer rows, in id order.
    stop2 = asyncio.Event()
    events2: list[str] = []

    async def run_resume() -> None:
        async for chunk in decision_events(pool, "bank_0", id_list[0], 0.01, stop2):
            if chunk.startswith("id:"):
                events2.append(chunk)

    task2 = asyncio.create_task(run_resume())
    await asyncio.sleep(0.05)
    stop2.set()
    await asyncio.wait_for(task2, timeout=2.0)
    resumed_ids = _event_ids(events2)
    assert resumed_ids == id_list[1:]
    assert resumed_ids == sorted(resumed_ids)


async def test_bank_isolation(env: dict[str, Any]) -> None:
    pool = env["pool"]
    connection = env["connection"]
    await _insert_decision_row(connection, "bank_0", "pmt_stream_b0")
    await _insert_decision_row(connection, "bank_1", "pmt_stream_b1")
    after_id = await connection.fetchval(
        "SELECT COALESCE(MAX(id), 0) FROM bank_decision_requests WHERE bank_id = $1", "bank_0"
    )
    # ensure bank_0 max excludes bank_1 by querying bank_0 only; after_id above already does.
    stop = asyncio.Event()
    events: list[str] = []

    async def run() -> None:
        async for chunk in decision_events(pool, "bank_0", after_id, 0.01, stop):
            if chunk.startswith("id:"):
                events.append(chunk)

    task = asyncio.create_task(run())
    await asyncio.sleep(0.05)
    stop.set()
    await asyncio.wait_for(task, timeout=2.0)
    assert all("pmt_stream_b1" not in chunk for chunk in events)
    # The bank_0 row inserted before the stream started is not replayed because after_id was newest.
    assert events == []


async def test_stop_ends_within_one_poll(env: dict[str, Any]) -> None:
    pool = env["pool"]
    stop = asyncio.Event()
    task = asyncio.create_task(
        _consume(pool, stop, 0.5)
    )
    await asyncio.sleep(0.01)
    started = time.monotonic()
    stop.set()
    await asyncio.wait_for(task, timeout=0.7)
    elapsed = time.monotonic() - started
    assert elapsed <= 0.7


async def _consume(pool: asyncpg.Pool, stop: asyncio.Event, poll_seconds: float) -> None:
    async for _chunk in decision_events(pool, "bank_0", 0, poll_seconds, stop):
        pass


async def test_keepalive_comment(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    pool = env["pool"]
    class FakeTime:
        def __init__(self) -> None:
            self.calls = 0

        def monotonic(self) -> float:
            self.calls += 1
            if self.calls == 1:
                return 0.0
            return KEEPALIVE_SECONDS

    monkeypatch.setattr(console_stream, "time", FakeTime())
    stop = asyncio.Event()
    chunks: list[str] = []

    async def run() -> None:
        async for chunk in decision_events(pool, "bank_0", 0, 0.01, stop):
            chunks.append(chunk)
            stop.set()

    await asyncio.wait_for(run(), timeout=2.0)
    assert any(chunk.strip() == ": keep-alive" for chunk in chunks)


async def test_route_media_type(env: dict[str, Any]) -> None:
    from starlette.requests import Request

    from api.v1.console_router import stream_decisions

    async def receive() -> dict[str, Any]:
        return {"type": "http.disconnect"}

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [(b"last-event-id", b"1")],
        "app": console_app,
    }
    request = Request(scope, receive)
    response = await stream_decisions("bank_0", request)
    assert response.media_type == "text/event-stream"


async def test_route_unknown_bank(env: dict[str, Any]) -> None:
    from api.v1.console_service import require_known_bank

    try:
        require_known_bank("not_a_bank")
    except Exception as error:  # noqa: BLE001
        assert getattr(error, "status", None) == 404
    else:
        raise AssertionError("expected 404")


async def test_route_malformed_last_event_id(env: dict[str, Any]) -> None:
    from starlette.requests import Request

    from api.v1.console_router import stream_decisions
    from api.v1.errors import ApiError

    async def receive() -> dict[str, Any]:
        return {"type": "http.disconnect"}

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [(b"last-event-id", b"not-an-int")],
        "app": console_app,
    }
    request = Request(scope, receive)
    try:
        await stream_decisions("bank_0", request)
    except ApiError as error:
        assert error.status == 422
    else:
        raise AssertionError("expected 422")


async def _get(path: str, headers: dict[str, str] | None = None) -> httpx.Response:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=console_app), base_url="http://test", timeout=5.0
    ) as client:
        return await client.get(path, headers=headers or {})
