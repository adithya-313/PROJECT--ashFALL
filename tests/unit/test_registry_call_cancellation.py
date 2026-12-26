# File: tests/unit/test_registry_call_cancellation.py
# Purpose: Level 24a: a registry call that ran out of time never blocks the calls after it.
"""
Why this test exists
    Under a burst of 32 payments some decisions never got an answer. The cause was in the installed library anyio:
    1. Many registry calls share a few connections. A lock lets one call at a time change a connection's state.
    2. A call that takes longer than the decision may wait is cancelled, also while it waits for that lock.
    3. Until anyio 4.13.0 a cancelled waiter stayed in the queue for a moment. If the lock was given back in that
       moment, the next caller saw a queue, lined up behind nobody, and waited for ever.

The test repeats exactly that order of events on the lock itself, because a real burst only hits it now and then.
"""

import asyncio

import anyio
import pytest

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
