# File: showcase/level_22_stack.py
# Purpose: The small running system behind the Level 22 screens: SIMULATED cases and payments in the showcase's own
#          schema, and the real console API serving them on the port the UI expects.
"""
WHAT: seed_screens() fills three banks. bank_0 has more open cases than one day's capacity, bank_1 has one prepared
case with payments around it, and bank_2 has nothing. console_api() runs the real console routes on 127.0.0.1:8100
for as long as its block lasts, and stopping it is how the "API is down" check is made.

WHY: The screens must be checked in a browser against the real API and the real database. Everything lives in the
showcase schema, which is dropped afterwards, so no container and no project data is touched.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

import asyncpg
import httpx
import orjson
import uvicorn

from core.config import config
from decisions.action_chooser import NO_ACTION_NAME, ActionCase, choose_action
from decisions.action_store import save_action_choice
from decisions.analyst_cases import load_daily_capacity, open_case_for_decision
from showcase import level_22_checks as c

HOST: str = "127.0.0.1"
#: The port ui/vite.config.ts forwards /api/engine to.
CONSOLE_PORT: int = 8100
CONSOLE_URL: str = f"http://{HOST}:{CONSOLE_PORT}"

FLOOD_BANK: str = "bank_0"
PREPARED_BANK: str = "bank_1"
EMPTY_BANK: str = "bank_2"
RUN_SCREENS: str = "2200000000000006"
#: One day after the other checks' runs, so the queue, which shows a bank's newest run, shows this one.
DECIDED_AT: datetime = c.DECIDED_AT + timedelta(days=1)
#: Seconds to wait for the API to accept its first request.
START_TIMEOUT_SECONDS: float = 15.0


@dataclass(frozen=True)
class SeededScreens:
    """What was put into the database: the prepared case, its account, and how many cases wait in the full bank."""

    case_id: int
    account_id: str
    flood_open: int


@dataclass(frozen=True)
class Payment:
    """One SIMULATED payment as the bank stored it."""

    payment_id: str
    sender: str
    receiver_vpa: str
    amount_paise: int
    minutes_before: int
    decision: str
    score: float


async def save_payment(connection: asyncpg.Connection, bank_id: str, receiver: str | None, payment: Payment) -> None:
    """
    WHAT: Stores one decided payment, and the credit it made on the receiving account when that is at this bank.

    WHY: The account page joins the decision with the money movement, so a received payment needs both rows.

    Args:
        connection: The owner's connection inside the showcase schema.
        bank_id: The bank that decided the payment.
        receiver: The receiving account when the bank holds it, otherwise None.
        payment: The payment to store.
    """
    event_time = DECIDED_AT - timedelta(minutes=payment.minutes_before)
    request = {
        "payment_id": payment.payment_id,
        "sender_account_id": payment.sender,
        "receiver_bank_id": bank_id,
        "receiver_vpa": payment.receiver_vpa,
        "amount_paise": payment.amount_paise,
        "event_time": event_time.isoformat(),
        "channel": "upi_app",
        "payee_type": "person",
    }
    await connection.execute(
        """
        INSERT INTO bank_decision_requests (
            bank_id, payment_id, request, decision, mode, decision_path, score_raw, score_calibrated, reason_codes
        )
        VALUES ($1, $2, $3::jsonb, $4, 'shadow', 'model', $5, $5, '[]'::jsonb)
        """,
        bank_id, payment.payment_id, orjson.dumps(request).decode(), payment.decision, payment.score,
    )
    if receiver is None:
        return
    await connection.execute(
        """
        INSERT INTO transactions (
            source, account_id, amount, bank_id, payment_id, side, counterparty_vpa, amount_paise, event_time, status
        )
        VALUES ('world', $1, $2, $3, $4, 'credit', $5, $6, $7, 'success')
        """,
        receiver, Decimal(payment.amount_paise) / 100, bank_id, payment.payment_id,
        f"{payment.sender}@upi", payment.amount_paise, event_time,
    )


async def save_payments_around(connection: asyncpg.Connection, bank_id: str, account_id: str) -> None:
    """Stores a pass-through pattern around one account: seven people pay in, and most of it leaves within the hour."""
    vpa = f"{account_id}@upi"
    paid_in = [(480_000, 95, "hold", 0.91), (350_000, 90, "warn", 0.52), (120_000, 84, "allow", 0.12),
               (275_000, 78, "hold", 0.88), (90_000, 71, "allow", 0.08), (60_000, 66, "allow", 0.05),
               (150_000, 60, "allow", 0.17)]
    paid_out = [(900_000, 48, "hold", 0.94), (420_000, 41, "warn", 0.61), (30_000, 35, "allow", 0.04)]
    for number, (amount, minutes, decision, score) in enumerate(paid_in):
        payment = Payment(f"pay-in-{number}", f"payer-{number}", vpa, amount, minutes, decision, score)
        await save_payment(connection, bank_id, account_id, payment)
    for number, (amount, minutes, decision, score) in enumerate(paid_out):
        payment = Payment(f"pay-out-{number}", account_id, f"next-hop-{number}@upi", amount, minutes, decision, score)
        await save_payment(connection, bank_id, None, payment)


async def save_complaint(connection: asyncpg.Connection, bank_id: str, account_id: str) -> None:
    """Stores one complaint label about the account, so the case page has a report to show."""
    await connection.execute(
        """
        INSERT INTO labels (
            run_id, bank_id, label_id, source, account_id, payment_ids, verdict, claimed_type, arrival_time
        )
        VALUES ($1, $2, $3, 'complaint', $4, $5, 'fraud', 'upi_collect', $6)
        """,
        RUN_SCREENS, bank_id, f"{RUN_SCREENS}-lbl-screens", account_id, ["pay-in-0"],
        DECIDED_AT - timedelta(minutes=20),
    )


async def open_flood(connection: asyncpg.Connection, seed: int) -> int:
    """
    Opens cases in the flood bank until they pass one day's capacity by a quarter; returns how many are open.

    The number follows the configured capacity, so a changed config/case_queue.yaml still gives an overflow.
    """
    wanted = load_daily_capacity() * 5 // 4
    opened = 0
    for case, _ in c.generate_population(wanted * 2, seed):
        if opened == wanted:
            break
        opened += int(await store_and_open(connection, dataclasses.replace(case, bank_id=FLOOD_BANK)) is not None)
    c.require(opened == wanted, f"only {opened} of {wanted} flood cases could be opened")
    return opened


async def store_and_open(connection: asyncpg.Connection, case: ActionCase) -> int | None:
    """Runs one account through the real chooser and store, and returns its new case, or None when nothing was done."""
    choice = choose_action(case, c.COSTS)
    decision_id = await save_action_choice(connection, RUN_SCREENS, case, choice, DECIDED_AT, c.COSTS_SHA256)
    return await open_case_for_decision(connection, decision_id)


async def seed_screens(workspace: Any) -> SeededScreens:
    """
    WHAT: Fills the full bank and prepares the one case of the second bank; the third bank stays empty.

    Args:
        workspace: The showcase workspace with its connection and seed.

    Returns:
        The prepared case and the size of the queue, for the checks to compare with.

    Raises:
        ValueError: when the generated population cannot fill the queue or gives no case to prepare.
    """
    flood_open = await open_flood(workspace.connection, workspace.seed)
    population = c.generate_population(int(c.setting("normal_day_cases")), workspace.seed + 1)
    acting = next(
        (case for case, _ in population if choose_action(case, c.COSTS).chosen_action != NO_ACTION_NAME), None
    )
    if acting is None:
        raise ValueError("no generated account needs an action, so no case can be prepared")
    prepared = dataclasses.replace(acting, bank_id=PREPARED_BANK)
    await save_payments_around(workspace.connection, PREPARED_BANK, prepared.account_id)
    await save_complaint(workspace.connection, PREPARED_BANK, prepared.account_id)
    case_id = await store_and_open(workspace.connection, prepared)
    c.require(case_id is not None, "the prepared case was not opened")
    assert case_id is not None
    return SeededScreens(case_id=case_id, account_id=prepared.account_id, flood_open=flood_open)


async def wait_until_answering(server: asyncio.Task[None]) -> None:
    """Returns when the API answers; raises when it stopped (the port is taken) or never answers in time."""
    deadline = asyncio.get_running_loop().time() + START_TIMEOUT_SECONDS
    async with httpx.AsyncClient(base_url=CONSOLE_URL, timeout=2.0) as client:
        while asyncio.get_running_loop().time() < deadline:
            if server.done():
                raise ValueError(f"the console API could not start on port {CONSOLE_PORT}; is another one running?")
            with contextlib.suppress(httpx.TransportError):
                await client.get("/v1/console/banks")
                return
            await asyncio.sleep(0.1)
    raise ValueError(f"the console API did not answer within {START_TIMEOUT_SECONDS:g} s")


async def serve(server: uvicorn.Server) -> None:
    """Runs the server; uvicorn ends a failed start with SystemExit, which must not end the whole showcase."""
    with contextlib.suppress(SystemExit):
        await server.serve()


@contextlib.asynccontextmanager
async def console_api(workspace: Any) -> AsyncIterator[None]:
    """
    WHAT: Serves the real console routes from the showcase schema, with console writes allowed, until the block ends.

    WHY: The browser needs a real address. The writes switch is a process setting, so it is put back afterwards.
    """
    pool = await asyncpg.create_pool(
        dsn=workspace.dsn, min_size=1, max_size=4, server_settings={"search_path": workspace.schema_name}
    )
    settings = uvicorn.Config(c.build_console_app(pool), host=HOST, port=CONSOLE_PORT, log_level="error")
    server = uvicorn.Server(settings)
    saved_switch = config.console_writes_enabled
    config.console_writes_enabled = True
    running = asyncio.create_task(serve(server))
    try:
        await wait_until_answering(running)
        yield
    finally:
        config.console_writes_enabled = saved_switch
        server.should_exit = True
        await running
        await pool.close()
