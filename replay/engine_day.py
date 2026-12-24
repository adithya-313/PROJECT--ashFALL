# File: replay/engine_day.py
# Purpose: Run a recorded world through the whole engine: features, day close, live scores, traces and liens, on the
#          world's own clock, and let the caller look at every step (Level 23d).
"""
What this file does
    replay/runner.py sends a recorded world through the real pipeline: the bank API code, the outbox, Kafka, the
    pollers, Redis and the day close. It stops at the payment decisions. This file adds what a running system does
    beside them: it scores accounts again as their events arrive, runs the money traces that complaints started, and
    settles their liens and hold requests.

When a step happens
    Before every payment decision, once the pipeline has taken in everything up to that moment. Nothing happens in the
    time between two payments, so nothing is missed: a trace looks at the ledger as it stood when the complaint came in,
    whenever it is run.

What it does not decide
    Every part is an option of EngineDayOptions and off by default. With all of them off this is the plain replay, and
    a dataset made with it is the same to the last byte.

Used by
    The Level 23 part c and part d showcases. The caller's inspect function sees an EngineStep and can end the run.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

import asyncpg

from core.config import config
from decisions.money_trace import load_trace_policy
from decisions.trace_actions import TraceDesk, settle_traces
from decisions.trace_worker import build_trace_desk, no_national_delay
from features.account_keys import get_default_settings
from features.day_close import PayeeRiskScorer
from features.live_account_risk import BankProgress, rescore_changed_accounts
from nationalsim.hold_desk import Latency
from replay.runner import ReplayHookContext, ReplayResult, run_replay
from world.bank_connectors import load_bank_modes
from world.bank_feed import BankFeed
from world.replay_recording import RecordedWorld

__all__ = ["EngineDayOptions", "EngineStep", "Inspect", "run_engine_day"]


@dataclass(frozen=True)
class EngineDayOptions:
    """
    What runs beside the replay. Each option is given by the caller and never read from the environment, so a switch
    that was left on cannot change a result.

    Fields:
        day_close_scores: The day close scores its accounts with the model on Triton (replay_payee_risk_scoring).
        live_scores: Accounts are scored again as their events arrive, and liens may use those scores (A-079).
        trace_complaints: A complaint starts a money trace, and every step runs and settles the traces that are open.
        latency: How long a message between two banks takes, in world minutes. No delay by default.
    """

    day_close_scores: bool = False
    live_scores: bool = False
    trace_complaints: bool = False
    latency: Latency = no_national_delay


@dataclass
class EngineStep:
    """
    What the caller can look at after a step.

    Fields:
        now: The world's clock.
        run_id: The world's run id.
        pool: A pool on the run's own schema. Use decisions.trace_store.bank_session for one bank's rights.
        redis_client: The run's own Redis.
        settled: Every trace that has been run so far: bank -> trace id -> its last state.
    """

    now: datetime
    run_id: str
    pool: asyncpg.Pool
    redis_client: Any
    settled: dict[str, dict[int, str]] = field(default_factory=dict)


#: Called after every step. True ends the run: the rest of the world is not needed.
Inspect = Callable[[EngineStep], Awaitable[bool]]


class _Finished(Exception):
    """Ends the replay when the caller has seen enough."""


class _Engine:
    """The part of the run that happens beside the replay."""

    def __init__(
        self, run_id: str, options: EngineDayOptions, scorer: PayeeRiskScorer | None, inspect: Inspect | None,
        database_url: str, redis_client_factory: Callable[[Any], Any],
    ) -> None:
        """Remembers what to do. Connections are opened at the first step, because the workspace exists only then."""
        self.options, self.scorer, self.inspect = options, scorer, inspect
        self.database_url, self.redis_client_factory = database_url, redis_client_factory
        self.run_id = run_id
        self.banks = tuple(sorted(load_bank_modes()))
        self.progress = [BankProgress(bank_id) for bank_id in self.banks]
        self.policy = load_trace_policy()
        self.view: EngineStep | None = None
        self.desk: TraceDesk | None = None

    async def _open(self, context: ReplayHookContext) -> EngineStep:
        """Opens the connections to the run's workspace, once."""
        redis_client = self.redis_client_factory(context.workspace)
        if self.options.trace_complaints:
            self.desk = build_trace_desk(redis_client, self.policy, live_scores=self.options.live_scores)
        pool = await asyncpg.create_pool(
            self.database_url, min_size=1, max_size=4,
            server_settings={"search_path": context.workspace.postgres_schema},
        )
        return EngineStep(
            context.decision_step.world_time, self.run_id, pool, redis_client, {bank: {} for bank in self.banks}
        )

    async def step(self, context: ReplayHookContext) -> None:
        """
        One step: live scores first, then the traces, then the caller. In this order a complaint that came in since the
        last step is judged with every score that could have been made before it.
        """
        if self.view is None:
            self.view = await self._open(context)
        view = self.view
        view.now = context.decision_step.world_time
        if self.options.live_scores:
            await self._score_changed_accounts(view)
        if self.desk is not None:
            states = await settle_traces(view.pool, self.banks, self.policy, self.desk, self.options.latency)
            for bank_id, found in states.items():
                view.settled[bank_id].update(found)
        if self.inspect is not None and await self.inspect(view):
            raise _Finished

    async def _score_changed_accounts(self, view: EngineStep) -> None:
        """One round of live account risk per bank, on the run's own watermarks."""
        assert self.scorer is not None
        async with view.pool.acquire() as connection:
            for progress in self.progress:
                await rescore_changed_accounts(
                    connection, view.redis_client, run_id=self.run_id, progress=progress, scorer=self.scorer,
                    settings=get_default_settings(), kept_scores=config.live_account_risk_kept_scores,
                    run_scoped_watermarks=True,
                )

    async def close(self) -> None:
        """Closes what _open opened. The replay removes the workspace itself."""
        if self.view is not None:
            await self.view.pool.close()
            self.view.redis_client.close()


async def run_engine_day(
    recorded: RecordedWorld,
    feed: BankFeed,
    *,
    database_url: str,
    base_redis_url: str,
    redis_client_factory: Callable[[Any], Any],
    options: EngineDayOptions = EngineDayOptions(),
    scorer: PayeeRiskScorer | None = None,
    inspect: Inspect | None = None,
    before_drop_hook: Callable[[Any], Awaitable[None]] | None = None,
) -> ReplayResult | None:
    """
    Purpose:
        Runs a recorded world through the engine with the chosen parts switched on.

    Inputs:
        recorded, feed: The world and what its banks see of it. The same pair can be run again and again.
        database_url: The Postgres that gets the run's own schema.
        base_redis_url, redis_client_factory: The Redis server, and how to open the run's own database on it.
        options: What runs beside the replay.
        scorer: The account model for live scores. Required when options.live_scores is on.
        inspect: Called after every step; True ends the run.
        before_drop_hook: Called at the end of a complete run, before its workspace is removed. A dataset is read here.

    Returns:
        The replay's own result, or None when inspect ended the run early.

    Side effects / errors:
        Builds and removes a Postgres schema, a Redis database and two Kafka topics. Raises ValueError when live scores
        are asked for without a scorer, and passes on every error of the replay and of the parts beside it.
    """
    if options.live_scores and scorer is None:
        raise ValueError("live scores need a scorer")
    beside = options.live_scores or options.trace_complaints or inspect is not None
    engine = _Engine(
        recorded.output.result.run_id, options, scorer, inspect, database_url, redis_client_factory
    )
    settings = replace(get_default_settings(), replay_payee_risk_scoring=options.day_close_scores)
    try:
        return await run_replay(
            recorded, feed, admin_pg=database_url, base_redis_url=base_redis_url,
            redis_client_factory=redis_client_factory, decisions_per_event_payment=True,
            before_decision_hook=engine.step if beside else None, before_drop_hook=before_drop_hook,
            account_settings=settings, trace_complaints=options.trace_complaints,
        )
    except _Finished:
        return None
    finally:
        await engine.close()
