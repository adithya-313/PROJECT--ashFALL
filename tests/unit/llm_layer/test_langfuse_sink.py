# File: tests/unit/llm_layer/test_langfuse_sink.py
# Purpose: Records arrive at Langfuse complete, and a refusal of any kind is noticed instead of counted as sent.

import json
from datetime import datetime, timezone
from typing import Any

import httpx
import pytest

from llm.langfuse_sink import LangfuseRefused, LangfuseSink, langfuse_events
from llm.tracing import CallRecord

pytestmark = pytest.mark.anyio

STARTED = datetime(2026, 12, 28, 3, 0, tzinfo=timezone.utc)
GOOD = CallRecord(
    "call-1", "bank_1 decision 41", "analyst_copilot", 1, "0" * 64, ({"role": "user", "content": "facts"},), STARTED,
    "grounded", sentences=("the score is {score}.",), model="m", prompt_tokens=210, answer_tokens=40, seconds=1.5,
)
DOWN = CallRecord(
    "call-2", "bank_1 decision 42", "analyst_copilot", 1, "0" * 64, (), STARTED, "unavailable", problem="no answer",
)


def sink_with(answer: Any) -> LangfuseSink:
    """A sink whose server is the given function."""
    http = httpx.AsyncClient(transport=httpx.MockTransport(answer), base_url="http://langfuse")
    return LangfuseSink(http, "public", "very-secret")


def test_a_good_call_becomes_a_trace_with_its_generation() -> None:
    trace, generation = langfuse_events(GOOD)
    assert (trace["type"], generation["type"]) == ("trace-create", "generation-create")
    assert generation["body"]["traceId"] == trace["body"]["id"] == "call-1"
    assert generation["body"]["usage"] == {"input": 210, "output": 40, "unit": "TOKENS"}
    assert generation["body"]["endTime"] == "2026-12-28T03:00:01.500000+00:00"
    assert len({trace["id"], generation["id"]}) == 2, "Langfuse drops a second event with the same id"


def test_a_call_without_an_answer_has_its_problem_and_no_made_up_numbers() -> None:
    body = langfuse_events(DOWN)[1]["body"]
    assert (body["level"], body["statusMessage"]) == ("WARNING", "no answer")
    assert not {"model", "endTime", "usage"} & set(body)


async def test_all_records_go_in_one_request_with_the_keys() -> None:
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(207, json={"successes": [], "errors": []})

    await sink_with(answer).send([GOOD, DOWN])
    [request] = seen
    assert request.url.path == "/api/public/ingestion"
    assert request.headers["authorization"].startswith("Basic ")
    assert len(json.loads(request.content)["batch"]) == 4


@pytest.mark.parametrize(
    ("status", "body", "error"),
    [
        (401, {}, httpx.HTTPStatusError),
        (500, {}, httpx.HTTPStatusError),
        (207, {"successes": [], "errors": [{"id": "x", "status": 400, "message": "facts"}]}, LangfuseRefused),
    ],
)
async def test_a_refusal_is_an_error_and_shows_neither_the_secret_nor_the_content(
    status: int, body: dict[str, Any], error: type[Exception]
) -> None:
    with pytest.raises(error) as failure:
        await sink_with(lambda _: httpx.Response(status, json=body)).send([GOOD])
    assert "very-secret" not in str(failure.value) and "facts" not in str(failure.value)
