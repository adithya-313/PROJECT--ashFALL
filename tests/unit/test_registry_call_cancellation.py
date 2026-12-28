# File: tests/unit/test_registry_call_cancellation.py
# Purpose: Level 24a: a registry call that ran out of time never blocks the calls after it.
"""
Why this test exists
    Under a burst of 32 payments some decisions never got an answer. The cause was in the installed library anyio:
    1. Many registry calls share a few connections. A lock lets one call at a time change a connection's state.
    2. A call that takes longer than the decision may wait is cancelled, also while it waits for that lock.
    3. Until anyio 4.13.0 a cancelled waiter stayed in the queue for a moment. If the lock was given back in that
       moment, the next caller saw a queue, lined up behind nobody, and waited for ever.

The first test repeats exactly that order of events on the lock itself, because a real burst only hits it now and then.

The other tests cover a second fault of the same kind, in the library httpcore (1.0.9 is its newest version). There a
cancelled call can leave its connection marked as taken for ever. RegistryCalls in features/registry_prefetch.py avoids
it by never cancelling a call that has started.
"""

import asyncio

import anyio
import pytest

from features.registry_prefetch import RegistryCalls, RegistryGateway, prefetch_registry_answers
from nationalsim.bank_client import create_shared_http_client

pytestmark = pytest.mark.anyio

#: Long enough for a slow test machine. A healthy lock answers at once.
PATIENCE_SECONDS = 5


async def test_a_lock_is_free_again_after_its_only_waiter_was_cancelled() -> None:
    lock = anyio.Lock()
    await lock.acquire()

    waiting_call = asyncio.create_task(lock.acquire())
    # sleep(0) lets the other task run until it has to wait, so it now stands in the queue.
    await asyncio.sleep(0)

    waiting_call.cancel()  # The call ran out of time. It has not left the queue yet.
    lock.release()  # The owner is finished in the same moment.

    # Raises TimeoutError when the lock has no owner but nobody can have it.
    await asyncio.wait_for(lock.acquire(), PATIENCE_SECONDS)
    assert lock.locked()


async def _too_slow_server(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """
    Plays a registry which answers every question correctly, but 20 ms late while many are asked at once.
    One connection carries many questions, one after the other, as with the real registry.
    """
    answer = b'{"status":"no_match","match":false}'
    try:
        while True:
            head = await reader.readuntil(b"\r\n\r\n")
            length = next(int(line[15:]) for line in head.lower().split(b"\r\n") if line.startswith(b"content-length:"))
            await reader.readexactly(length)
            await asyncio.sleep(0.02)
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (len(answer), answer))
    except (asyncio.IncompleteReadError, ConnectionError):
        writer.close()


async def test_the_registry_answers_again_after_an_overload() -> None:
    """
    1000 questions come in within about a second, for a registry that can answer 200 of them in that time. Nearly all
    of them run out of time. Afterwards single questions are asked with plenty of time, and each must get its answer.

    Without RegistryCalls this fails: a cancelled call can leave its connection marked as taken for ever, and once
    all 4 connections are lost, no question is ever sent again.
    """
    server = await asyncio.start_server(_too_slow_server, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    gateway = RegistryGateway(
        http_client=create_shared_http_client(4, 4, 2.0), base_url=f"http://127.0.0.1:{port}",
        client_timeout_seconds=2.0, retry_backoff_seconds=0.2, registry_timeout_seconds=0.01, max_calls_at_once=4,
    )
    client = gateway.client_for("bank_0", "ab" * 8)

    async def ask(timeout_seconds: float) -> bool:
        """Asks one question. Returns whether the answer came in time."""
        answers = await prefetch_registry_answers(client, [("account", "a" * 64)], timeout_seconds)
        return not answers[("account", "a" * 64)].timed_out

    try:
        overload = []
        for _ in range(1000):
            overload.append(asyncio.create_task(ask(0.01)))
            await asyncio.sleep(0.001)
        in_time = sum(await asyncio.gather(*overload))
        assert in_time < 100, "this was not an overload, so the test would prove nothing"

        assert [await ask(1.0) for _ in range(10)] == [True] * 10
    finally:
        await asyncio.wait_for(gateway.aclose(), PATIENCE_SECONDS)
        server.close()


async def test_no_more_calls_than_connections_are_under_way() -> None:
    """
    Three questions for a registry that never answers, with two places: the third is never sent. So calls cannot
    pile up behind a dead registry. At shutdown the two open calls are ended.
    """
    sent, ended = [], []

    class SilentClient:
        """A registry client whose calls hang until somebody ends them."""

        async def screen(self, identifier_hash: str, identifier_type: str = "account", as_of: None = None) -> None:
            sent.append(identifier_hash)
            try:
                await asyncio.Event().wait()
            finally:
                ended.append(identifier_hash)

    calls = RegistryCalls(max_calls_at_once=2)
    client = calls.through(SilentClient())  # type: ignore[arg-type]
    questions = [("account", "a"), ("account", "b"), ("account", "c")]
    answers = await prefetch_registry_answers(client, questions, 0.02)

    assert [answer.timed_out for answer in answers.values()] == [True, True, True]
    assert sent == ["a", "b"]
    assert ended == [], "a call that has started must not be cancelled"
    await asyncio.wait_for(calls.aclose(), PATIENCE_SECONDS)
    assert sorted(ended) == ["a", "b"]
