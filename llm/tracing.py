# File: llm/tracing.py
# Purpose: Record every model call for later study, without ever slowing down or breaking an explanation.
"""
What this file does
    An explanation puts a record of its model call into a queue and goes on at once. A background job takes records out
    of the queue and hands them to a sink, the part that sends them to the tracing server. So the tracing server is
    never in the way of an explanation (ground rule 8 of the plan).

When the tracing server is down
    Sending fails, the records of that attempt are counted as lost, and the job goes on with the next ones. When
    records come faster than they can be sent, the queue fills up and new records are thrown away and counted. The
    explanations notice nothing, and the memory used does not grow.

What is recorded
    What the model was told and what it wrote. Names are hidden from the model (llm/facts.py), so they do not reach
    the tracing server either.

The sink
    Any object with "async send(records)". llm/langfuse_sink.py has the one for Langfuse.

Read next
    llm/grounded_writer.py, which makes the records.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from core.logging import get_logger
from llm.settings import LlmSettings

__all__ = ["CallRecord", "Tracer", "TraceSink"]

logger = get_logger(__name__)


@dataclass(frozen=True)
class CallRecord:
    """
    One model call.

    Fields:
        call_id: A number of its own for each call, to find it again.
        subject: What the text is about, for example "decision 41".
        prompt_name, prompt_version, prompt_sha256: Which prompt was used, and the fingerprint of its text.
        messages: What the model was told.
        started_at: When the call started, by the computer's clock. It is never used as a time in the world.
        outcome: grounded, not_grounded, bad_answer or unavailable.
        problem: Why there is no grounded text, or None.
        sentences: What the model wrote, before the values were filled in. Empty when there was no usable answer.
        model, prompt_tokens, answer_tokens, seconds: From the answer. None when there was none.
    """

    call_id: str
    subject: str
    prompt_name: str
    prompt_version: int
    prompt_sha256: str
    messages: tuple[dict[str, str], ...]
    started_at: datetime
    outcome: str
    problem: str | None = None
    sentences: tuple[str, ...] = ()
    model: str | None = None
    prompt_tokens: int | None = None
    answer_tokens: int | None = None
    seconds: float | None = None


class TraceSink(Protocol):
    """What the tracer needs from the part that sends records. ("Protocol" only describes the shape of an object.)"""

    async def send(self, records: Sequence[CallRecord]) -> None:
        """Sends the records together, or raises when it could not."""


class Tracer:
    """
    The queue and its background job.

    Counters, for a metric or a test:
        sent: Records the sink accepted.
        lost: Records thrown away because the queue was full, sending failed, or the program stopped.
    """

    def __init__(self, sink: TraceSink, settings: LlmSettings) -> None:
        self._sink = sink
        self._timeout = settings.trace_send_timeout_seconds
        self._queue: asyncio.Queue[CallRecord] = asyncio.Queue(maxsize=settings.trace_queue_size)
        self._job: asyncio.Task[None] | None = None
        self._failing = False
        self.sent = 0
        self.lost = 0

    def start(self) -> None:
        """Starts the background job. Raises RuntimeError when it is already running."""
        if self._job is not None:
            raise RuntimeError("the tracer is already running")
        self._job = asyncio.create_task(self._send_until_cancelled())

    def record(self, record: CallRecord) -> None:
        """Puts a record into the queue. It never waits and never raises: a full queue loses the new record."""
        try:
            self._queue.put_nowait(record)
        except asyncio.QueueFull:
            self.lost += 1

    async def stop(self) -> None:
        """
        Sends what is still waiting, for at most one send timeout, and ends the job. What could not be sent in that
        time is counted as lost, so that a tracing server that hangs cannot hold up the end of the program.
        """
        if self._job is None:
            return
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._queue.join(), self._timeout)
        self._job.cancel()
        with suppress(asyncio.CancelledError):
            await self._job
        self._job = None
        while not self._queue.empty():
            self._queue.get_nowait()
            self._queue.task_done()
            self.lost += 1

    async def _send_until_cancelled(self) -> None:
        """The background job: takes everything that waits and sends it together, again and again."""
        while True:
            records = [await self._queue.get()]
            while not self._queue.empty():
                records.append(self._queue.get_nowait())
            await self._send(records)

    async def _send(self, records: list[CallRecord]) -> None:
        """
        One attempt to send. Whatever goes wrong in the sink ends here: tracing may lose records, but it must not end
        the job. The first failure in a row is logged, not each one, because a server that is down fails every time.
        """
        delivered = False
        try:
            await asyncio.wait_for(self._sink.send(records), self._timeout)
            delivered = True
            if self._failing:
                logger.info("LLM tracing works again", lost_so_far=self.lost)
            self._failing = False
        except Exception as error:
            if not self._failing:
                logger.warning("LLM tracing failed, explanations go on without it", error=repr(error))
            self._failing = True
        finally:
            # This also runs when stop() cancels the job in the middle of an attempt, so every record is counted once.
            if delivered:
                self.sent += len(records)
            else:
                self.lost += len(records)
            for _ in records:
                self._queue.task_done()
