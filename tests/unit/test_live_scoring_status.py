# File: tests/unit/test_live_scoring_status.py
# Purpose: Level 24a: an API that reads live scores says so when nobody writes them.

import asyncio
from contextlib import suppress
from typing import Any

import fakeredis
import httpx
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

import api.main as main
from api.services.live_scores_watch import LIVE_SCORES_UNAVAILABLE, watch_live_scores
from features.live_account_risk import run_live_account_risk
from features.live_scoring_status import HEARTBEAT_KEY, note_live_scoring, read_live_scores_state

pytestmark = pytest.mark.anyio


async def health() -> dict[str, Any]:
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")
    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    return body


async def test_health_shows_the_mismatch_only_when_the_api_reads_live_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    client = fakeredis.FakeRedis()
    monkeypatch.setattr(main.app.state, "redis_client", client, raising=False)
    monkeypatch.setattr(main.config, "live_account_risk_enabled", True)
    assert set(await health()) == {"status", "environment"}, "the tracer is off, so nobody reads live scores"

    monkeypatch.setattr(main.config, "money_tracer_enabled", True)
    assert (await health())["live_scores"] == "missing"
    note_live_scoring(client, "writing", 60)
    assert (await health())["live_scores"] == "writing"
    assert 0 < client.ttl(HEARTBEAT_KEY) <= 60, "a pipeline that stopped must disappear by itself"


def test_a_redis_that_does_not_answer_is_unknown_and_a_strange_word_is_an_error() -> None:
    class Down:
        def get(self, _key: str) -> None:
            raise RedisConnectionError("down")

    assert read_live_scores_state(Down()) == "unknown"
    client = fakeredis.FakeRedis()
    client.set(HEARTBEAT_KEY, "sleeping")
    with pytest.raises(ValueError, match="sleeping"):
        read_live_scores_state(client)


async def test_the_metric_follows_the_state() -> None:
    client = fakeredis.FakeRedis()
    for state, expected in (("writing", 0.0), (None, 1.0)):
        client.flushall()
        LIVE_SCORES_UNAVAILABLE.set(-1)
        if state is not None:
            note_live_scoring(client, "writing", 60)
        watch = asyncio.create_task(watch_live_scores(client))
        for _ in range(200):
            await asyncio.sleep(0.01)
            if LIVE_SCORES_UNAVAILABLE._value.get() != -1:
                break
        watch.cancel()
        with suppress(asyncio.CancelledError):
            await watch
        assert LIVE_SCORES_UNAVAILABLE._value.get() == expected


@pytest.mark.parametrize(("seconds", "expected"), [(60, "writing"), (None, "missing")])
async def test_the_scoring_job_leaves_a_sign_of_life_even_with_nothing_to_score(
    seconds: int | None, expected: str
) -> None:
    client = fakeredis.FakeRedis()
    stop = asyncio.Event()

    async def one_round(_pause: float) -> None:
        stop.set()

    # Without a watermark the job never reaches Postgres or the model, so neither is needed here.
    await run_live_account_risk(
        None, client, run_id="66db9aa439b092ee", banks=["bank_0"], scorer=None, settings=None,  # type: ignore[arg-type]
        pause_seconds=1, kept_scores=5, stop_event=stop, sleep=one_round, heartbeat_seconds=seconds,
    )
    assert read_live_scores_state(client) == expected
