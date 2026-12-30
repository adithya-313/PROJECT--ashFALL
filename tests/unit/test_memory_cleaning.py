# File: tests/unit/test_memory_cleaning.py
# Purpose: What the API loads at its start is left out of Python's memory cleaning, and new rubbish is still removed.

import gc
import weakref

from core.memory_monitor import spare_the_start_from_cleaning


class _Pair:
    """Two of these that point at each other are never freed by counting references; only the cleaning finds them."""

    other: "_Pair"


def test_the_start_is_put_aside_and_new_rubbish_is_still_removed() -> None:
    library = [[number] for number in range(1000)]
    try:
        spare_the_start_from_cleaning()
        assert gc.get_freeze_count() >= len(library)

        first, second = _Pair(), _Pair()
        first.other, second.other = second, first
        gone = weakref.ref(first)
        del first, second
        gc.collect()
        assert gone() is None
    finally:
        gc.unfreeze()
