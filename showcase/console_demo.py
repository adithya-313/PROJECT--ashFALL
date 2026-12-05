# File: showcase/console_demo.py
# Purpose: Starts the local console demo: the Level 19 live stack with the console routes on, the tiny live world
#          run through it, the console API on 8100 and the read-only Testbed API on 8200. It prints the URLs and the
#          overview total, waits for Ctrl+C, then removes everything it started.

"""Long-running demo entry point."""

from __future__ import annotations

import asyncio
import sys

from showcase.level_19_live import compose
from showcase.level_20_u import console_overview, start_console_stack, stop_console_stack


async def main() -> None:
    """Starts the demo, prints what to open and the measured overview, and waits for Ctrl+C."""
    try:
        state = await start_console_stack()
        print("Console API: http://127.0.0.1:8100")
        print("Console UI: cd ui && npm run dev  (then open http://127.0.0.1:5173/engine/live?bank=bank_0)")
        print("Testbed API: http://127.0.0.1:8200")
        print(f"Run id: {state['run_id']}")
        overview = await console_overview()
        print(
            f"Overview decisions: {overview['total']} (allow {overview['allow']}, warn {overview['warn']}, "
            f"hold {overview['hold']}, unscored {overview['unscored']})"
        )
        await asyncio.Event().wait()
    except KeyboardInterrupt:
        print("Stopping console demo...")
    finally:
        await stop_console_stack()
        services = compose(None, "ps", "--format", "{{.Service}}").split()
        print("Cleaned up; running compose services: " + (", ".join(services) if services else "none"))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)
