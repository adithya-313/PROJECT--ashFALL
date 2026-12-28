# File: benchmarks/machine_state.py
# Purpose: Finds out whether the laptop is calm enough for its times to mean anything, and keeps it awake meanwhile.
"""
Why this file exists
    On 28 December 2026 the same code ran twice on the same laptop, two hours apart. With every background part off, a
    usual decision took 51 ms in the first run and 32 ms in the second. The first run failed its budget, the second
    held it. The code was not the difference, the laptop was: something else used it. So before a speed is measured,
    this file looks at the laptop, waits until it is calm, and writes down what it found.

What it never does
    It never looks at a RESULT. It only decides when a measurement starts, before anything is measured. Choosing the
    better of two results afterwards would be cheating; waiting for a quiet laptop is not.

What it looks at
    1. Power: on battery, Windows slows the processor down to save energy.
    2. The processor: how busy it is while our own services only wait.
    3. A fixed piece of work: how many milliseconds it takes. It decides nothing, but it stands in the report, so two
       runs can be compared later. The same work taking twice as long means a slower laptop, for example a hot one.

Only Windows answers 1 and 2. Elsewhere, or when Windows gives no answer, they count as unknown and stop nothing.
"""

from __future__ import annotations

import ctypes
import hashlib
import platform
import time
from collections.abc import Callable

#: Above this share the processor counts as busy. Our waiting services use a few percent; a browser, a build or a game
#: uses more. To change this: a lower number waits longer and measures cleaner.
BUSY_PERCENT = 20.0
#: Busy or not is judged over this time, so that a single short peak does not count.
LOOK_SECONDS = 15.0
#: How long to wait for a calm laptop before giving up.
WAIT_LIMIT_SECONDS = 1800.0
PAUSE_SECONDS = 30.0
#: The two orders to Windows behind keep_awake: "from now on" and "the computer is needed" (SetThreadExecutionState).
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


class _FileTime(ctypes.Structure):
    """How Windows hands over a time: one big number in two halves, in steps of 100 nanoseconds."""

    _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_uint32)]

    def steps(self) -> int:
        """The two halves put together."""
        return (self.high << 32) + self.low


class _PowerStatus(ctypes.Structure):
    """The answer of GetSystemPowerStatus. Only ac_line is used: 0 is battery, 1 is plugged in, 255 is unknown."""

    _fields_ = [
        ("ac_line", ctypes.c_uint8), ("battery_flag", ctypes.c_uint8), ("battery_percent", ctypes.c_uint8),
        ("saver", ctypes.c_uint8), ("life_seconds", ctypes.c_uint32), ("full_life_seconds", ctypes.c_uint32),
    ]


def _windows() -> ctypes.CDLL | None:
    """The part of Windows that answers these questions, or None on another system."""
    return ctypes.windll.kernel32 if platform.system() == "Windows" else None  # type: ignore[attr-defined,no-any-return,unused-ignore]


def on_battery() -> bool | None:
    """True on battery, False when plugged in, None when unknown."""
    system, status = _windows(), _PowerStatus()
    if system is None or not system.GetSystemPowerStatus(ctypes.byref(status)) or status.ac_line not in (0, 1):
        return None
    return status.ac_line == 0


def _processor_times() -> tuple[int, int] | None:
    """The time all processor cores were idle and the time they were there at all, since the start of Windows."""
    system, idle, kernel, user = _windows(), _FileTime(), _FileTime(), _FileTime()
    if system is None or not system.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        return None
    # In this answer the idle time is already part of the kernel time.
    return idle.steps(), kernel.steps() + user.steps()


def busy_percent(seconds: float = LOOK_SECONDS) -> float | None:
    """
    How busy the whole processor was during the next `seconds`, from 0 to 100. None when unknown.
    Example: 12 cores of which 3 worked all the time are 25.0.
    """
    before = _processor_times()
    if before is None:
        return None
    time.sleep(seconds)
    after = _processor_times()
    if after is None or after[1] == before[1]:
        return None
    return round(100 * (1 - (after[0] - before[0]) / (after[1] - before[1])), 1)


def fixed_work_ms() -> float:
    """
    The milliseconds of a fixed piece of work on one core, the best of 5 tries.
    The best and not the average, because it tells what the processor can do when nothing interrupts it.
    """
    tries = []
    for _ in range(5):
        started = time.perf_counter()
        block = b"x" * 64
        for _ in range(50_000):
            block = hashlib.sha256(block).digest()
        tries.append((time.perf_counter() - started) * 1000)
    return round(min(tries), 1)


def keep_awake() -> None:
    """Tells Windows not to go to sleep by itself until this program ends. Closing the lid still wins."""
    system = _windows()
    if system is not None:
        # The numbers are flags of 32 bits; c_uint32 keeps the highest one from being read as a minus sign.
        system.SetThreadExecutionState(ctypes.c_uint32(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))


def wait_until_calm(
    battery: Callable[[], bool | None] = on_battery,
    busy: Callable[[], float | None] = busy_percent,
    pause: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> str:
    """
    Returns a line about the laptop as soon as it is plugged in and calm. The four arguments are there for the tests.

    Raises TimeoutError after WAIT_LIMIT_SECONDS and says what was in the way.
    Example of the line: "the laptop is calm: plugged in, processor 6.2% busy, fixed work 27.4 ms".
    """
    deadline = clock() + WAIT_LIMIT_SECONDS
    while True:
        unplugged, percent = battery(), busy()
        if unplugged:
            obstacle = "it runs on battery, please plug it in"
        elif percent is not None and percent > BUSY_PERCENT:
            obstacle = f"its processor is {percent}% busy with other work ({BUSY_PERCENT}% is allowed)"
        else:
            power = "power unknown" if unplugged is None else "plugged in"
            load = "processor unknown" if percent is None else f"processor {percent}% busy"
            return f"the laptop is calm: {power}, {load}, fixed work {fixed_work_ms()} ms"
        if clock() >= deadline:
            raise TimeoutError(f"the laptop was not calm for {WAIT_LIMIT_SECONDS / 60:.0f} minutes: {obstacle}")
        print(f"waiting for a calm laptop: {obstacle}", flush=True)
        pause(PAUSE_SECONDS)
