# File: llm/client.py
# Purpose: Ask the local LLM server one question and return its answer, or say plainly why there is none.
"""
What this file does
    Sends one request to the LLM server and reads the reply. The server speaks the "OpenAI-compatible" protocol, which
    both vLLM and SGLang offer, so this file does not depend on which of the two runs.

Two kinds of failure, kept apart
    LlmUnavailable   nobody answered in time, or the server had an error. Trying again later can help.
    LlmBadAnswer     the server answered, but the answer cannot be used. The caller must not show it.

What it never does
    It never tries again by itself. A second try would double the waiting time while the server is struggling. The
    person who opened the case can ask again.

Read next
    llm/grounded_writer.py, which calls this and checks the answer.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from llm.settings import LlmSettings

__all__ = ["LlmAnswer", "LlmBadAnswer", "LlmClient", "LlmError", "LlmUnavailable"]

#: The path of the chat endpoint in the OpenAI-compatible protocol.
CHAT_PATH = "/v1/chat/completions"

#: The name of our form in the request. The protocol asks for one; the server gives it no meaning.
FORM_NAME = "explanation"


class LlmError(Exception):
    """There is no usable answer. The two classes below say which kind of failure it was."""


class LlmUnavailable(LlmError):
    """The LLM server could not be reached, was too slow, or reported an error."""


class LlmBadAnswer(LlmError):
    """The LLM server answered with something that is not a complete answer in the form we asked for."""


@dataclass(frozen=True)
class LlmAnswer:
    """
    One complete answer.

    Fields:
        content: The answer, already read from JSON.
        model: The model that wrote it, as the server names it.
        prompt_tokens, answer_tokens: How much the model read and wrote. A token is a piece of a word; the cost of an
            explanation is worked out from these.
        seconds: How long the call took, seen from here.
    """

    content: Any
    model: str
    prompt_tokens: int
    answer_tokens: int
    seconds: float


def _read_reply(reply: Any, seconds: float) -> LlmAnswer:
    """
    Takes the answer out of the server's reply.

    Raises LlmBadAnswer when a part is missing, when the answer was cut off at max_answer_tokens (finish_reason is then
    "length" instead of "stop"), or when it is not JSON.
    """
    try:
        choice = reply["choices"][0]
        finish_reason = choice["finish_reason"]
        text = choice["message"]["content"]
        model = str(reply["model"])
        prompt_tokens = int(reply["usage"]["prompt_tokens"])
        answer_tokens = int(reply["usage"]["completion_tokens"])
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise LlmBadAnswer(f"the server's reply has not the expected parts: {error!r}") from error
    if finish_reason != "stop":
        raise LlmBadAnswer(f"the answer is not complete, the server stopped because of {finish_reason!r}")
    try:
        content = json.loads(text)
    except (TypeError, ValueError) as error:
        raise LlmBadAnswer("the answer is not JSON") from error
    return LlmAnswer(content, model, prompt_tokens, answer_tokens, seconds)


class LlmClient:
    """
    Asks the LLM server.

    The httpx client that holds the connection comes from outside, with the server's address as its base_url. The
    caller closes it, and a test can pass one that answers by itself.
    """

    def __init__(self, http: httpx.AsyncClient, settings: LlmSettings) -> None:
        self._http = http
        self._settings = settings

    async def ask(self, messages: Sequence[dict[str, str]], schema: dict[str, Any]) -> LlmAnswer:
        """
        Sends the messages and waits for one answer.

        Inputs:
            messages: The conversation, each message with a "role" (system or user) and its "content".
            schema: The form of the answer, from llm/structured_output.py.

        Returns the answer. Raises LlmUnavailable or LlmBadAnswer.
        """
        request = {
            "model": self._settings.model,
            "messages": list(messages),
            "max_tokens": self._settings.max_answer_tokens,
            # 0 makes the model always choose its most likely next word, so the same facts give the same text as far
            # as the server allows.
            "temperature": 0,
            "response_format": {"type": "json_schema", "json_schema": {"name": FORM_NAME, "schema": schema}},
        }
        started = time.perf_counter()
        try:
            response = await self._http.post(CHAT_PATH, json=request, timeout=self._settings.request_timeout_seconds)
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            # Only the status is passed on. The body can repeat the whole prompt.
            raise LlmUnavailable(f"the LLM server answered with status {error.response.status_code}") from error
        except httpx.HTTPError as error:
            raise LlmUnavailable(f"no answer from the LLM server: {type(error).__name__}") from error
        seconds = time.perf_counter() - started
        try:
            reply = response.json()
        except ValueError as error:
            raise LlmBadAnswer("the server's reply is not JSON") from error
        return _read_reply(reply, seconds)
