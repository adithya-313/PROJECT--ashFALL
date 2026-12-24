# File: showcase/level_23_live_day.py
# Purpose: Run one SIMULATED day of a tiny world through the real pipeline, up to a complaint in the middle of the day,
#          and see what the bank can do about it at that moment (Level 23c).
"""
What is real here
    The replay engine sends the world's records to the real API code. Payments travel through the outbox and Kafka into
    Redis, everything else through the pollers, and every midnight the real day close scores the day with the model on
    Triton. Live account risk, the money tracer and the action chooser are the production functions.

What is SIMULATED
    The people, the gang, the payments and the complaint. Time is the world's own clock, so an hour of the world does
    not take an hour.

How the day is run
    Before every payment decision the replay brings the pipeline up to date and then calls LiveDay.step. With live
    account risk switched on, step scores the accounts that changed. As soon as the complaint has been stored, step
    has it traced and settled, notes what came of it and stops the run: the rest of the world is not needed.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import asyncpg

from api.v1.bank_service import request_trace
from api.v1.models import ComplaintRequest
from core.config import config
from core.config_validator import load_yaml
from decisions.analyst_cases import load_daily_capacity, read_case_queue
from decisions.money_trace import load_trace_policy
from decisions.trace_actions import settle_traces
from decisions.trace_store import bank_session, load_trace
from decisions.trace_worker import build_trace_desk, no_national_delay
from features.account_keys import get_default_settings
from features.account_summaries import IST
from features.live_account_risk import BankProgress, rescore_changed_accounts
from features.live_risk_store import read_live_risk
from features.payee_risk_store import read_day_close_risk
from replay.pipeline import feed_with_labels
from replay.runner import ReplayHookContext, run_replay
from showcase.isolation import get_showcase_database_url
from showcase.level_16_support import RejectingTransport, host_redis_factory, host_side_redis_url
from showcase.level_23_checks import require, setting
from world.bank_connectors import MockBankConnectors, load_bank_modes
from world.bank_feed import BankFeed, BankFeedComplaint, resolve_bank_id
from world.bank_feed_config import load_bank_feed_config
from world.gang_config import gang_config_from_plain
from world.interactive_records import RunnerSettings
from world.interactive_runner import FastRunSettings, prepare_world
from world.replay_recording import RecordedWorld, record_world_for_replay

REPO_ROOT: Path = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class DayOutcome:
    """
    What the banks knew and did when the complaint came in. All times are world time, written as ISO strings.

    Fields:
        live_scores: Whether live account risk was switched on.
        complaint: The complaint: its id, the banks, the accused account and when it was received.
        disputed_paise: The disputed payments added together.
        first_activity: When the accused account first did anything in this world.
        traced_at: The world clock when the trace was run.
        day_close_scores: How many accounts the day closes before the complaint had scored.
        accused_day_close_score: The accused account's day-close score, or None.
        accused_live_score: Its live score from before the complaint, or None: moment, raw score and rules fired.
        scored_at: The world clock when a live score first covered that activity, or None.
        trace_states: How each bank's trace ended.
        proposal: What the accused account's bank did: skip reason, held amount and decision.
        queue: The accused account's bank's analyst queue, as (account, chosen action).
    """

    live_scores: bool
    complaint: dict[str, Any]
    disputed_paise: int
    first_activity: str
    traced_at: str
    day_close_scores: int
    accused_day_close_score: float | None
    accused_live_score: dict[str, Any] | None
    scored_at: str | None
    trace_states: dict[str, list[str]]
    proposal: dict[str, Any]
    queue: list[tuple[str, str]]

    def as_numbers(self) -> dict[str, Any]:
        """The outcome as plain values, for the showcase report."""
        return asdict(self)


class _DayIsOver(Exception):
    """Stops the replay once the complaint has been dealt with."""


def record_world() -> tuple[RecordedWorld, BankFeed]:
    """Simulates the world of config/showcase_level_23.yaml and projects what each bank gets to see of it."""
    block = setting("live_day_world")
    settings = FastRunSettings(
        block["seed"], block["n_people"], block["n_shops"], block["n_days"], block["range_name"]
    )
    prepared = prepare_world(settings, None)
    modes, feed_config = load_bank_modes(), load_bank_feed_config()
    connectors = MockBankConnectors(
        transports={bank: RejectingTransport() for bank in modes},
        modes=modes,
        account_bank_map={
            account: resolve_bank_id(ledger.bank_index, feed_config)
            for ledger in prepared.world.ledgers for account in ledger.accounts
        },
        clock_start=prepared.plan.clock.start_date,
        feed_config=feed_config,
        decision_timeout_seconds=feed_config.decision_timeout_seconds,
        loop=asyncio.get_running_loop(),
    )
    gang = gang_config_from_plain(load_yaml(REPO_ROOT / setting("live_day_gang")))
    recorded = record_world_for_replay(
        settings, RunnerSettings(fraud_enabled=True), connectors, gang_configs=(gang,)
    )
    return recorded, feed_with_labels(recorded)


def find_same_day_complaint(feed: BankFeed, world_start: datetime) -> tuple[BankFeedComplaint, datetime]:
    """
    Finds the first complaint about an account that had done nothing in this world before that same day. No day close
    can know such an account yet. Returns the complaint and the time of the account's first activity.
    """
    active: dict[str, datetime] = {}
    records: list[Any] = []
    for payments in feed.payments_by_bank.values():
        records.extend(payments)
    for events in feed.account_events_by_bank.values():
        records.extend(events)
    for withdrawals in feed.withdrawals_by_bank.values():
        records.extend(withdrawals)
    for record in records:
        if record.event_time >= world_start:
            active[record.account_id] = min(active.get(record.account_id, record.event_time), record.event_time)
    complaints = sorted(
        (complaint for bank in feed.complaints_by_bank.values() for complaint in bank), key=lambda c: c.received_at
    )
    for complaint in complaints:
        midnight = complaint.received_at.astimezone(IST).replace(hour=0, minute=0, second=0, microsecond=0)
        first = active.get(complaint.reported_account)
        if first is not None and midnight <= first < complaint.received_at:
            return complaint, first
    raise ValueError("this world has no complaint about an account that first moved on the same day")


class LiveDay:
    """The part of the day that happens beside the replay: live scoring, and the answer to the complaint."""

    def __init__(
        self, run_id: str, feed: BankFeed, complaint: BankFeedComplaint, first_activity: datetime, scorer: Any,
        live_scores: bool,
    ) -> None:
        """
        Args:
            run_id: The world's run id.
            feed: What the banks get to see.
            complaint, first_activity: From find_same_day_complaint.
            scorer: The account model.
            live_scores: The live account risk switch.
        """
        self.run_id, self.complaint, self.scorer = run_id, complaint, scorer
        self.first_activity, self.live_scores = first_activity, live_scores
        self.disputed_paise = sum(
            side.amount_paise for side in feed.payments_by_bank[complaint.reported_bank_id]
            if side.payment_id in complaint.payment_ids and side.side == "credit"
        )
        self.progress = {bank: BankProgress(bank) for bank in load_bank_modes()}
        self.scored_at: datetime | None = None
        self.outcome: DayOutcome | None = None

    async def step(self, context: ReplayHookContext) -> None:
        """Runs before each payment decision, when the pipeline has taken in everything up to that moment."""
        now = context.decision_step.world_time
        redis_client = host_redis_factory(context.workspace)
        async with asyncpg.create_pool(
            get_showcase_database_url(), min_size=1, max_size=4,
            server_settings={"search_path": context.workspace.postgres_schema},
        ) as pool:
            if self.live_scores:
                await self._score_changed_accounts(pool, redis_client, now)
            if await pool.fetchval(
                "SELECT count(*) FROM bank_complaints WHERE complaint_id = $1", self.complaint.complaint_id
            ):
                self.outcome = await self._answer_complaint(pool, redis_client, now)
        redis_client.close()
        if self.outcome is not None:
            raise _DayIsOver

    async def _score_changed_accounts(self, pool: asyncpg.Pool, redis_client: Any, now: datetime) -> None:
        """One round of live account risk per bank, as the live pipeline does it, on the world's clock."""
        async with pool.acquire() as connection:
            for progress in self.progress.values():
                await rescore_changed_accounts(
                    connection, redis_client, run_id=self.run_id, progress=progress, scorer=self.scorer,
                    settings=get_default_settings(), kept_scores=config.live_account_risk_kept_scores,
                    run_scoped_watermarks=True,
                )
        # The opening of an account, years ago, is an event too and gives it a first score. Only a score that has seen
        # the account's first activity in this world counts here.
        live = self._accused_live_risk(redis_client)
        if self.scored_at is None and live is not None and live.moment >= self.first_activity:
            self.scored_at = now

    def _accused_live_risk(self, redis_client: Any) -> Any:
        """The accused account's newest live score from before the complaint."""
        complaint = self.complaint
        return read_live_risk(
            redis_client, self.run_id, complaint.reported_bank_id, complaint.reported_account, complaint.received_at
        )

    async def _answer_complaint(self, pool: asyncpg.Pool, redis_client: Any, now: datetime) -> DayOutcome:
        """
        Has the complaint traced and settled, and notes the result. The API starts the trace itself when a complaint
        arrives over HTTP; the replay's bank client writes the complaint without HTTP, so the same function is called
        here.
        """
        complaint = self.complaint
        request = ComplaintRequest(
            complaint_id=complaint.complaint_id, complainant_account=complaint.complainant_account,
            reported_account=complaint.reported_account, reported_bank_id=complaint.reported_bank_id,
            payment_ids=list(complaint.payment_ids), claimed_type=complaint.claimed_type,  # type: ignore[arg-type]
            received_at=complaint.received_at,
        )
        async with bank_session(pool, complaint.bank_id)() as connection:
            await request_trace(connection, complaint.bank_id, request)
        policy = load_trace_policy()
        desk = build_trace_desk(redis_client, policy, live_scores=self.live_scores)
        states = await settle_traces(pool, tuple(self.progress), policy, desk, no_national_delay)

        bank = complaint.reported_bank_id
        async with bank_session(pool, bank)() as connection:
            traces = [await load_trace(connection, bank, trace_id) for trace_id in states[bank]]
            queue = await read_case_queue(connection, bank, self.run_id, load_daily_capacity(), limit=100)
        proposals = [
            proposal for trace in traces if trace is not None and trace.result is not None
            for proposal in trace.result["actions"]["proposals"] if proposal["account_id"] == complaint.reported_account
        ]
        require(len(proposals) == 1, f"expected one proposal about the accused account, got {proposals}")
        live = self._accused_live_risk(redis_client)
        day_close = read_day_close_risk(
            redis_client, self.run_id, bank, complaint.reported_account, complaint.received_at
        )
        return DayOutcome(
            live_scores=self.live_scores,
            complaint={
                "complaint_id": complaint.complaint_id, "victim_bank": complaint.bank_id, "accused_bank": bank,
                "accused_account": complaint.reported_account, "received_at": _ist(complaint.received_at),
            },
            disputed_paise=self.disputed_paise,
            first_activity=_ist(self.first_activity),
            traced_at=_ist(now),
            day_close_scores=sum(1 for _ in redis_client.scan_iter(match=f"*:{self.run_id}:*:payee_risk:*")),
            accused_day_close_score=None if day_close is None else day_close.raw_score,
            accused_live_score=None if live is None else {
                "moment": _ist(live.moment), "raw_score": live.raw_score, "rules_fired": live.rules_fired,
            },
            scored_at=None if self.scored_at is None else _ist(self.scored_at),
            trace_states={name: sorted(found.values()) for name, found in states.items()},
            proposal=proposals[0],
            queue=[(case.account_id, case.chosen_action) for case in queue.cases],
        )


def _ist(moment: datetime) -> str:
    """A moment in Indian time, as ISO text."""
    return moment.astimezone(IST).isoformat()


async def run_live_day(recorded: RecordedWorld, feed: BankFeed, scorer: Any, *, live_scores: bool) -> DayOutcome:
    """
    Purpose:
        Runs the world up to its same-day complaint and returns what came of it.

    Inputs:
        recorded, feed: From record_world. The same pair can be run again; every run gets a workspace of its own.
        scorer: The account model; the day close uses the one Triton serves at the configured address.
        live_scores: The live account risk switch.

    Side effects / errors:
        Builds and removes a replay workspace: a Postgres schema, a Redis database and two Kafka topics. Raises when
        the run ended without the complaint having been answered.
    """
    start = recorded.output.plan.clock.start_date
    world_start = datetime(start.year, start.month, start.day, tzinfo=IST)
    complaint, first_activity = find_same_day_complaint(feed, world_start)
    day = LiveDay(recorded.output.result.run_id, feed, complaint, first_activity, scorer, live_scores)
    try:
        await run_replay(
            recorded, feed, admin_pg=get_showcase_database_url(), base_redis_url=host_side_redis_url(),
            redis_client_factory=host_redis_factory, decisions_per_event_payment=True,
            before_decision_hook=day.step, idle_partition_advance=True,
            account_settings=replace(get_default_settings(), replay_payee_risk_scoring=True),
        )
    except _DayIsOver:
        pass
    require(day.outcome is not None, "the world ended before the complaint was answered")
    assert day.outcome is not None
    return day.outcome


def same_day(first: str, second: str) -> bool:
    """True when two ISO moments fall on the same Indian calendar day, so no day close lies between them."""
    return datetime.fromisoformat(first).date() == datetime.fromisoformat(second).date()


def hours_until_day_close(moment: str) -> float:
    """How many hours after a moment the day closes. Until then only a live score can exist."""
    at = datetime.fromisoformat(moment)
    midnight = at.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
    return (midnight - at).total_seconds() / 3600
