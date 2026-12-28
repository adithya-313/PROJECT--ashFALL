# File: tests/unit/llm_layer/test_tracing.py
# Purpose: Whatever happens to the tracing server, explanations go on, memory stays bounded and every record is counted.

import asyncio
import time
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timezone

import httpx
import pytest

from llm.grounded_writer import Prompt, write_grounded
from llm.tracing import CallRecord, Tracer
from tests.unit.llm_layer.support import SETTINGS, client_that, database, make_sheet, reply

pytestmark = pytest.mark.anyio


class Sink:
    """A tracing server that works, fails or hangs, as the test says."""

    def __init__(self, mood: str = "works") -> None:
        self.mood = mood
        self.received: list[str] = []

    async def send(self, records: Sequence[CallRecord]) -> None:
        if self.mood == "hangs":
            await asyncio.Event().wait()
        if self.mood == "fails":
            raise ConnectionError("tracing server is down")
        self.received += [record.call_id for record in records]


def a_record(call_id: str) -> CallRecord:
    return CallRecord(call_id, "decision 41", "p", 1, "0" * 64, (), datetime.now(timezone.utc), "grounded")


async def test_records_arrive_in_order() -> None:
    sink = Sink()
    tracer = Tracer(sink, SETTINGS)
    tracer.start()
    for call_id in "abc":
        tracer.record(a_record(call_id))
    await tracer.stop()
    assert sink.received == ["a", "b", "c"]
    assert (tracer.sent, tracer.lost) == (3, 0)


async def test_a_full_queue_loses_new_records_and_counts_them() -> None:
    tracer = Tracer(Sink(), SETTINGS)
    for number in range(10):
        tracer.record(a_record(str(number)))
    assert tracer.lost == 10 - SETTINGS.trace_queue_size


async def test_the_job_survives_a_failing_server_and_goes_on_when_it_is_back() -> None:
    sink = Sink("fails")
    tracer = Tracer(sink, SETTINGS)
    tracer.start()
    tracer.record(a_record("lost"))
    async with asyncio.timeout(3):
        while tracer.lost == 0:
            await asyncio.sleep(0)
    sink.mood = "works"
    tracer.record(a_record("arrives"))
    await tracer.stop()
    assert sink.received == ["arrives"]
    assert (tracer.sent, tracer.lost) == (1, 1)


async def test_an_attempt_that_hangs_is_given_up_and_the_next_records_arrive() -> None:
    sink = Sink("hangs")
    tracer = Tracer(sink, SETTINGS)
    tracer.start()
    tracer.record(a_record("hangs"))
    await asyncio.sleep(0.05)
    sink.mood = "works"
    tracer.record(a_record("arrives"))
    # The first attempt ends after one send timeout, 1 second. Nobody stops the tracer meanwhile.
    async with asyncio.timeout(5):
        while not sink.received:
            await asyncio.sleep(0.01)
    assert (sink.received, tracer.lost) == (["arrives"], 1)
    await tracer.stop()


async def test_a_hanging_server_cannot_hold_up_the_end_of_the_program() -> None:
    tracer = Tracer(Sink("hangs"), replace(SETTINGS, trace_send_timeout_seconds=2))
    tracer.start()
    tracer.record(a_record("in the middle of sending"))
    await asyncio.sleep(0.05)
    tracer.record(a_record("still waiting"))
    started = time.perf_counter()
    await tracer.stop()
    # stop() waits for one send timeout, 2 seconds. Trying both records in turn would take about 4.
    assert time.perf_counter() - started < 3
    assert (tracer.sent, tracer.lost) == (0, 2), "each record is counted exactly once"


async def test_starting_twice_is_refused_and_stopping_twice_is_harmless() -> None:
    tracer = Tracer(Sink(), SETTINGS)
    tracer.start()
    with pytest.raises(RuntimeError):
        tracer.start()
    await tracer.stop()
    await tracer.stop()


@pytest.mark.parametrize("mood", ["fails", "hangs"])
async def test_explanations_go_on_while_tracing_is_down(mood: str) -> None:
    tracer = Tracer(Sink(mood), SETTINGS)
    tracer.start()
    client = client_that(lambda _: httpx.Response(200, json=reply(["scored {score}."])))
    for _ in range(20):
        result = await asyncio.wait_for(
            write_grounded(
                client, SETTINGS, Prompt("p", 1, "x"), make_sheet(), database(), subject="d", tracer=tracer
            ),
            # Shorter than one send timeout, so waiting for the tracing server even once would fail here.
            timeout=0.9,
        )
        assert result.report.grounded
    await tracer.stop()
    assert (tracer.sent, tracer.lost) == (0, 20)
