# File: showcase/console_demo.py
# Purpose: Starts the local console demo: the Level 19 live stack with the console routes on, the tiny live world
#          run through it, the console API on 8100 and the read-only Testbed API on 8200. It prints the URLs and the
#          overview total, waits for Ctrl+C, then removes everything it started.

"""Long-running demo entry point."""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timezone
from typing import cast

from showcase.level_19_checks import (
    LIVE_MODES,
    SCORING_MODES,
    preload_payee_risk,
    wait_until_relay_drained,
    world_settings,
)
from showcase.level_19_live import LiveStack, compose, running_services
from showcase.level_20_u import (
    _STATE,
    BANK,
    WINDOW_SECONDS,
    _db,
    _ensure_console_api,
    _ensure_testbed_api,
    _stop_started_services,
    console_overview,
)
from world.bank_connectors import BankTransport, run_world_through_banks
from world.interactive_records import RunnerSettings
from world.interactive_runner import run_interactive_world


async def main() -> None:
    """Starts the demo, prints what to open and the measured overview, and waits for Ctrl+C."""
    try:
        settings = world_settings("live_world")
        runner = RunnerSettings(fraud_enabled=True)
        run_id = run_interactive_world(settings, runner).result.run_id
        stack = await LiveStack.start(run_id, console=True)
        try:
            preload = await preload_payee_risk(stack, settings, runner, run_id)
            report = await run_world_through_banks(
                settings, runner,
                transports=cast(dict[str, BankTransport], dict(stack.clients)),
                bank_modes=dict(LIVE_MODES), scoring_modes=dict(SCORING_MODES),
            )
            await wait_until_relay_drained(stack)
        except BaseException:
            await stack.stop()
            raise
        _STATE.update({"stack": stack, "preload": preload, "report": report, "run_id": run_id,
                       "host_url": stack.host_database_url})
        _STATE["services_before"] = running_services()
        _STATE.setdefault("started_at", datetime.now(timezone.utc))

        await _ensure_console_api()
        await _ensure_testbed_api()

        print("Console API: http://127.0.0.1:8100")
        print("Console UI: cd ui && npm run dev  (then open http://127.0.0.1:5173/engine/live?bank=bank_0)")
        print("Testbed API: http://127.0.0.1:8200")
        print(f"Run id: {run_id}")
        overview = await console_overview()
        connection = await _db()
        try:
            counts = await connection.fetchrow(
                "SELECT count(*) AS total,"
                " count(*) FILTER (WHERE decision_path = 'model') AS model_path,"
                " count(*) FILTER (WHERE decision_path = 'rules') AS rules_path,"
                " count(*) FILTER (WHERE decision_path = 'unscored') AS unscored_path,"
                " count(*) FILTER (WHERE decision = 'hold') AS held"
                " FROM bank_decision_requests WHERE bank_id = $1",
                BANK,
            )
        finally:
            await connection.close()
        total_count = int(counts["total"])
        model_count = int(counts["model_path"])
        rules_count = int(counts["rules_path"])
        unscored_count = int(counts["unscored_path"])
        if model_count + rules_count + unscored_count != total_count:
            raise ValueError(
                f"{model_count} model + {rules_count} rules + {unscored_count} unscored is not the stored "
                f"total {total_count}"
            )
        print(
            f"Window decisions (last {WINDOW_SECONDS} s): {overview['total']} "
            f"(allow {overview['allow']}, warn {overview['warn']}, hold {overview['hold']}, "
            f"unscored {overview['unscored']})"
        )
        print(
            f"Start-up counts: total={total_count} model_path={model_count} "
            f"rules_path={rules_count} unscored={unscored_count} held={int(counts['held'])}"
        )
        await asyncio.Event().wait()
    except KeyboardInterrupt:
        print("Stopping console demo...")
    finally:
        await _stop_started_services()
        services = compose(None, "ps", "--format", "{{.Service}}").split()
        print("Cleaned up; running compose services: " + (", ".join(services) if services else "none"))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)