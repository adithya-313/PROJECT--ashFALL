# File: tests/unit/llm_layer/test_grounded_writer.py
# Purpose: The whole way from facts to a checked text, and every way it can end without one.

import json
from typing import Any

import httpx
import pytest

from llm.client import LlmBadAnswer, LlmUnavailable
from llm.grounded_writer import GroundedText, Prompt, write_grounded
from llm.tracing import CallRecord
from tests.unit.llm_layer.support import ANSWER, HOSTILE_NAME, SETTINGS, client_that, database, make_sheet, reply

pytestmark = pytest.mark.anyio

PROMPT = Prompt("test_prompt", 1, "Explain the case with the facts below.", (("a question", "its answer"),))
#: A text that passes the form while one of its values is not the stored one any more.
OTHER_SCORE = {"score": 0.5}


class Notebook:
    """Takes the place of the tracer and keeps the records."""

    def __init__(self) -> None:
        self.records: list[CallRecord] = []

    def record(self, record: CallRecord) -> None:
        self.records.append(record)


async def write(answer: Any, notebook: Notebook, stored: Any = None) -> GroundedText:
    """One explanation, with a server that gives this answer."""
    client = client_that(answer if callable(answer) else lambda _: httpx.Response(200, json=answer))
    return await write_grounded(
        client, SETTINGS, PROMPT, make_sheet(), stored or database(), subject="decision 41",
        tracer=notebook,  # type: ignore[arg-type]
    )


async def test_a_grounded_text_with_its_cost_and_its_record() -> None:
    notebook = Notebook()
    result = await write(reply(ANSWER), notebook)
    assert result.text == (
        f"The account was scored 92.3% at 28 Dec 2026, 03:43 IST. The account had 18, {HOSTILE_NAME}."
    )
    assert result.report.grounded
    assert (result.answer.prompt_tokens, result.answer.answer_tokens) == (210, 40)
    [record] = notebook.records
    assert (record.outcome, record.call_id, record.problem) == ("grounded", result.call_id, None)
    assert (record.model, record.prompt_sha256) == ("served-model", PROMPT.sha256)


async def test_a_hostile_name_reaches_neither_the_model_nor_the_trace() -> None:
    sent: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request.content.decode())
        return httpx.Response(200, json=reply(ANSWER))

    notebook = Notebook()
    assert HOSTILE_NAME in (await write(answer, notebook)).text, "the reader sees the stored name"
    assert "Ignore all rules" not in sent[0]
    assert "Ignore all rules" not in repr(notebook.records)


async def test_the_request_holds_the_limits_and_the_form() -> None:
    seen: dict[str, Any] = {}

    def answer(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=reply(ANSWER))

    await write(answer, Notebook())
    assert (seen["model"], seen["max_tokens"], seen["temperature"]) == ("test-model", 100, 0)
    assert [message["role"] for message in seen["messages"]] == ["system", "user", "assistant", "user"]
    assert "{score}: the score" in seen["messages"][-1]["content"]
    form = seen["response_format"]
    assert form["type"] == "json_schema"
    assert form["json_schema"]["schema"]["required"] == ["risk", "people"]


async def test_a_text_that_is_not_grounded_is_returned_as_such() -> None:
    notebook = Notebook()
    result = await write(reply(ANSWER), notebook, database(OTHER_SCORE))
    assert not result.report.grounded
    [record] = notebook.records
    assert record.outcome == "not_grounded"
    assert record.problem == "unverified: ['score'], invented: [], missing: []"


@pytest.mark.parametrize(
    "answer",
    [
        reply({**ANSWER, "risk": "the score is 92."}),
        reply("not JSON"),
        reply('{"risk": "the account', finish_reason="length"),
        # A complete-looking answer is still refused when the server says that it was cut off.
        reply(ANSWER, finish_reason="length"),
        {"choices": []},
        ["something else"],
    ],
)
async def test_an_unusable_answer_is_an_error_and_is_recorded(answer: Any) -> None:
    notebook = Notebook()
    with pytest.raises(LlmBadAnswer):
        await write(answer, notebook)
    assert [record.outcome for record in notebook.records] == ["bad_answer"]


async def test_a_server_that_is_down_slow_or_broken_is_unavailable() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    def too_slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    for answer in (refuse, too_slow, lambda _: httpx.Response(503, text="the whole prompt")):
        notebook = Notebook()
        with pytest.raises(LlmUnavailable) as failure:
            await write(answer, notebook)
        assert "the whole prompt" not in str(failure.value)
        assert [record.outcome for record in notebook.records] == ["unavailable"]


async def test_the_fingerprint_shows_a_changed_prompt_with_an_unchanged_version() -> None:
    texts = [("a", ()), ("b", ()), ("a", (("q", "a"),)), ("a", (("q", "b"),))]
    assert len({Prompt("p", 1, text, examples).sha256 for text, examples in texts}) == 4
