# File: core/memory_monitor.py
# Purpose: Reports how much memory the API uses, all its processes together (Level 24b).
"""
prometheus_client reports a program's memory by itself, but not when several processes share one metrics page, as our
API does (infra/docker/gunicorn_conf.py). So every process writes down its own memory here, and the page adds them up.

The number is the "resident" memory: what really occupies the computer's memory now. Libraries that the processes
share are counted once per process, so the sum is a little too high.
"""

import asyncio
import gc
import os
from pathlib import Path

from prometheus_client import Gauge

__all__ = [
    "API_MEMORY",
    "read_own_memory_bytes",
    "spare_the_start_from_cleaning",
    "watch_own_memory",
]

#: Prometheus asks every 5 seconds (infra/docker/prometheus.yml).
CHECK_EVERY_SECONDS = 5.0

API_MEMORY = Gauge(
    "ashfall_api_memory_bytes",
    "Memory in use by all running processes of the API",
    multiprocess_mode="livesum",  # "live": a process that has ended no longer counts
)


def read_own_memory_bytes(status_file: Path = Path("/proc/self/statm")) -> int | None:
    """
    The resident memory of this process, or None on a system without /proc, like Windows.

    Linux keeps the numbers of every process in small files. The second word of statm is the resident memory, counted
    in pages. Example: "90000 25000 ..." with pages of 4096 bytes is 102,400,000 bytes.
    """
    if not status_file.is_file():
        return None
    pages = int(status_file.read_text(encoding="ascii").split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE")


def spare_the_start_from_cleaning() -> None:
    """
    Takes all that is loaded so far out of Python's memory cleaning. Call it once, when the start is over.

    Python now and then looks through ALL its objects for ones that nobody uses any more (garbage collection), and the
    program stands still meanwhile. The API holds about 226,000 objects after its start, mostly libraries, and one
    look took 58 ms on a Linux test machine: more than half of the 100 ms a decision may take. Those objects are never
    given back while the API runs, so looking at them is useless. gc.freeze() puts them aside; the cleaning then only
    looks at what the requests create, and it goes on working as before.
    """
    # Clean once first, so that no rubbish of the start is put aside for ever.
    gc.collect()
    gc.freeze()


async def watch_own_memory() -> None:
    """Keeps the metric up to date until it is cancelled. Ends at once where the memory cannot be read."""
    while True:
        used = read_own_memory_bytes()
        if used is None:
            return
        API_MEMORY.set(used)
        await asyncio.sleep(CHECK_EVERY_SECONDS)
