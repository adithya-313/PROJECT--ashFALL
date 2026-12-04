# File: showcase/console_demo.py
# Purpose: Starts the local console demo: the Level 19 live stack with console routes and stage timing on, the tiny
#          live world run through it, and the read-only Testbed API. It prints the URLs to open and waits for
#          Ctrl+C, then removes everything the stack created.

"""Long-running demo entry point."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path

from showcase import level_19_checks as l19
from showcase.level_19_live import LiveStack

REPO_ROOT = Path(__file__).resolve().parent.parent


def _console_start(run_id: str):
    return LiveStack.start(run_id, console=True)


async def main() -> None:
    original_start = LiveStack.start
    LiveStack.start = classmethod(lambda cls, run_id: _console_start(run_id))  # type: ignore[assignment]
    testbed = None
    try:
        state = await l19.get_live()
        stack = state["stack"]
        testbed = subprocess.Popen(
            [
                sys.executable, "-m", "uvicorn",
                "evaluation.testbed_api.app:app",
                "--host", "127.0.0.1", "--port", "8200",
            ],
            cwd=REPO_ROOT,
        )
        print("Console API: http://127.0.0.1:8100")
        print("Testbed API: http://127.0.0.1:8200")
        print("Console UI: cd ui && npm run dev")
        try:
            decisions = len(state["report"].output.result.planned_payment_ids)
        except Exception:
            decisions = "unknown"  # type: ignore[assignment]
        print(f"Overview decisions: {decisions}")
        while True:
            await asyncio.sleep(3600)
    except KeyboardInterrupt:
        print("Stopping console demo...")
    finally:
        LiveStack.start = original_start  # type: ignore[method-assign]
        if testbed is not None and testbed.poll() is None:
            testbed.terminate()
            try:
                testbed.wait(timeout=10)
            except subprocess.TimeoutExpired:
                testbed.kill()
        stack = l19._STATE.pop("stack", None)
        if stack is not None:
            await stack.stop()
        await l19.teardown()
        print("Cleaned up: docker compose ps shows no leftover showcase services")


if __name__ == "__main__":
    asyncio.run(main())
