# File: llm/langfuse_sink.py
# Purpose: Send the records of model calls to a Langfuse server of version 2 or 3.
"""
What this file does
    Langfuse is a program that stores model calls and shows them in a browser. This file turns our records
    (llm/tracing.py) into its messages. Each record becomes two events: a trace, which is what the call was for, and a
    generation, which is the call itself with its tokens and time.

Only this file knows Langfuse
    It uses the ingestion endpoint, which Langfuse has deprecated: version 4 no longer has it in its normal setting.
    We use version 2 because it needs only Postgres; the newer ones ask for more memory than the author's laptop has.
    To move to a newer version, write another class with the same send method and use it in the copilot's process.

Errors
    send raises when anything was not accepted. The tracer counts the records as lost and goes on.

Read next
    llm/tracing.py, which calls send in the background.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta
from typing import Any

import httpx

from llm.tracing import CallRecord

__all__ = ["LangfuseRefused", "LangfuseSink", "langfuse_events"]

INGESTION_PATH = "/api/public/ingestion"


class LangfuseRefused(Exception):
    """Langfuse answered, but did not store every event."""


def langfuse_events(record: CallRecord) -> list[dict[str, Any]]:
    """
    Turns one record into the two events Langfuse expects.

    The ids are made from the call's own id, so sending the same record twice changes nothing: Langfuse knows an event
    by its id. Values that are not known are left out instead of being sent as null.
    """
    started = record.started_at.isoformat()
    trace: dict[str, Any] = {
        "id": record.call_id,
        "name": record.prompt_name,
        "timestamp": started,
        "output": list(record.sentences),
        "tags": [record.outcome],
        "metadata": {"subject": record.subject, "outcome": record.outcome, "problem": record.problem},
    }
    generation: dict[str, Any] = {
        "id": f"{record.call_id}-generation",
        "traceId": record.call_id,
        "name": record.prompt_name,
        "startTime": started,
        "input": list(record.messages),
        "output": list(record.sentences),
        "level": "DEFAULT" if record.outcome == "grounded" else "WARNING",
        "metadata": {"prompt_version": record.prompt_version, "prompt_sha256": record.prompt_sha256},
    }
    if record.problem is not None:
        generation["statusMessage"] = record.problem
    if record.model is not None:
        generation["model"] = record.model
    if record.seconds is not None:
        generation["endTime"] = (record.started_at + timedelta(seconds=record.seconds)).isoformat()
    if record.prompt_tokens is not None and record.answer_tokens is not None:
        generation["usage"] = {"input": record.prompt_tokens, "output": record.answer_tokens, "unit": "TOKENS"}
    return [
        {"id": f"{record.call_id}-trace-event", "type": "trace-create", "timestamp": started, "body": trace},
        {
            "id": f"{record.call_id}-generation-event", "type": "generation-create", "timestamp": started,
            "body": generation,
        },
    ]


class LangfuseSink:
    """
    The part of the tracer that talks to Langfuse.

    The httpx client comes from outside with the server's address as its base_url. The two keys belong to the Langfuse
    project; they come from the environment and are never logged.
    """

    def __init__(self, http: httpx.AsyncClient, public_key: str, secret_key: str) -> None:
        self._http = http
        self._login = httpx.BasicAuth(public_key, secret_key)

    async def send(self, records: Sequence[CallRecord]) -> None:
        """
        Sends all records in one request.

        Raises httpx.HTTPError when the server cannot be reached or refuses the request, and LangfuseRefused when it
        reports an error for single events: it then answers with status 207 and a list of errors.
        """
        events = [event for record in records for event in langfuse_events(record)]
        response = await self._http.post(INGESTION_PATH, json={"batch": events}, auth=self._login)
        response.raise_for_status()
        errors = response.json().get("errors", [])
        if errors:
            # Only the number and the states are passed on. A message can repeat what was sent.
            states = sorted({str(error.get("status")) for error in errors})
            raise LangfuseRefused(f"{len(errors)} of {len(events)} events were refused, status {', '.join(states)}")
