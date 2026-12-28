# File: features/live_account_risk.py
# Purpose: Score accounts again as their events arrive, so their risk does not wait for midnight (Level 23c, A-079).
"""
What this file does
    A loop in the live bank pipeline. Every round it asks, per bank: which accounts had something happen to them since
    the last round? Those accounts are scored with the same code and the same model as the day close, and the scores
    go to features/live_risk_store.py.

Which accounts are due
    The ones with a payment, an account event, a withdrawal, a confirmed fraud or a complaint. An event only counts
    once the bank's ingestion watermark has passed it. Before that, the account's state in Redis may still miss it, and
    the score would be made from half the facts. On a quiet topic the watermark, and so the score, only
    moves on when the idle rule is switched on (features/idle_partitions.py).

Which moment a score belongs to
    Event time only (rule 30): the time of the account's latest event, never the clock on the wall. An event that
    arrives late has an older time than the last score. The account is then scored again for the later of the two
    moments, so the newest score always contains everything known.

Restarts
    Nothing about the progress is stored. After a restart the first round finds every account of the run once more.
    That gives the same scores again, so nothing is lost and nothing is counted twice.

Errors
    When the model server does not answer, the round is logged and tried again; ingestion goes on, because payment
    decisions depend on it. Every other error stops the pipeline, as it does for its other jobs.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import partial
from typing import Any, Literal

from decisions.rules_config import RulesConfig
from features.account_keys import AccountFeaturesSettings
from features.day_close import PayeeRiskScorer, load_triton_account_max_batch_size, score_accounts_at
from features.ingest_watermark import get_bank_watermark
from features.live_risk_store import newest_live_moment, write_live_risk
from features.live_scoring_status import note_live_scoring
from features.payee_risk_store import AccountRisk

__all__ = [
    "BankProgress",
    "ChangedAccount",
    "find_changed_accounts",
    "rescore_changed_accounts",
    "run_live_account_risk",
]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Feed:
    """
    One table that says something happened to an account.

    Fields:
        table: The table's name.
        arrival: When the bank stored a row. The world clock's time when there is one, otherwise the database's.
        row_id: The column that starts with the run id.
        event_time: When it happened.
        account: The account it happened to.
        join: What else has to be read to know the account.
        only: Which rows count.
    """

    table: str
    arrival: str
    row_id: str
    event_time: str = "f.event_time"
    account: str = "f.account_id"
    join: str = ""
    only: str = "true"


#: The five feeds a watermark waits for. They change an account's state in Redis in features/account_stream.py and
#: features/account_labels.py, by the same rules as here.
FEEDS: tuple[Feed, ...] = (
    Feed("transactions", "COALESCE(f.arrival_time, f.created_at)", "f.payment_id"),
    Feed("bank_account_events", "COALESCE(f.arrival_time, f.created_at)", "f.event_id"),
    Feed("bank_withdrawals", "COALESCE(f.arrival_time, f.recorded_at)", "f.withdrawal_id"),
    Feed(
        "bank_feedback",
        "COALESCE(f.arrival_time, f.created_at)",
        "f.payment_id",
        account="t.account_id",
        join="JOIN transactions t ON t.bank_id = f.bank_id AND t.payment_id = f.payment_id AND t.side = 'credit'",
        only="f.outcome = 'confirmed_fraud'",
    ),
    Feed(
        "bank_complaints",
        "COALESCE(f.arrival_time, f.created_at)",
        "f.complaint_id",
        event_time="f.received_at",
        account="f.reported_account",
        only="f.reported_bank_id = f.bank_id",
    ),
)


@dataclass
class BankProgress:
    """
    How far one bank has been scored.

    Fields:
        bank_id: The bank.
        scored_through: The watermark of the last finished round, or None before the first.
        finished_ids: Per table, a row id up to which every row has been dealt with. It only keeps the queries short.
    """

    bank_id: str
    scored_through: datetime | None = None
    finished_ids: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class ChangedAccount:
    """
    What the new events of one account add up to.

    Fields:
        event_time: When the latest of them happened. The account is scored for this moment.
        first_arrival: When the bank stored the first of them, so how long the account has been waiting for a score.
    """

    event_time: datetime
    first_arrival: datetime


#: Called after each stored batch with the database's clock and the first arrival of every account in the batch.
ScoresStored = Callable[[datetime, list[datetime]], None]


class ModelServerError(Exception):
    """The model server gave no answer. The round is tried again later."""


class _WatchedScorer:
    """Hands rows to the real scorer and marks its errors, so they can be told apart from defects in our own code."""

    def __init__(self, scorer: PayeeRiskScorer) -> None:
        self._scorer = scorer
        #: Called after every answer. The loop uses it to leave a sign of life.
        self.on_answer: Callable[[], None] = lambda: None

    async def score(self, rows: list[list[float]]) -> list[float]:
        """Returns the scorer's answer. Raises ModelServerError, with the first error as its cause, when it fails."""
        try:
            scores = await self._scorer.score(rows)
        except Exception as error:
            raise ModelServerError(str(error)) from error
        self.on_answer()
        return scores


async def find_changed_accounts(
    connection: Any, run_id: str, progress: BankProgress, watermark: datetime
) -> dict[str, ChangedAccount]:
    """
    Purpose:
        Finds the accounts that something happened to since the last round.

    Inputs:
        connection: Postgres connection that may read the bank's rows.
        run_id: The run. Rows of other runs in the same tables are left out (rule 32).
        progress: The bank and how far it has been scored.
        watermark: The bank's ingestion watermark. Rows that arrived later wait for the next round.

    Returns:
        account_id -> the time of its latest new event and the arrival of its first one.

    Side effects / errors:
        Five reads. Database errors are passed on.
    """
    changed: dict[str, ChangedAccount] = {}
    for feed in FEEDS:
        rows = await connection.fetch(
            f"""
            SELECT {feed.account} AS account_id, max({feed.event_time}) AS event_time,
                   min({feed.arrival}) AS first_arrival
            FROM {feed.table} f {feed.join}
            WHERE f.bank_id = $1 AND f.id > $2 AND starts_with({feed.row_id}, $3)
              AND {feed.arrival} <= $4 AND ($5::timestamptz IS NULL OR {feed.arrival} > $5) AND {feed.only}
            GROUP BY 1
            """,
            progress.bank_id,
            progress.finished_ids.get(feed.table, 0),
            f"{run_id}-",
            watermark,
            progress.scored_through,
        )
        for row in rows:
            account_id = str(row["account_id"])
            found = ChangedAccount(row["event_time"], row["first_arrival"])
            # The same account can appear in several feeds, for example with a payment and a complaint.
            earlier = changed.get(account_id, found)
            changed[account_id] = ChangedAccount(
                event_time=max(earlier.event_time, found.event_time),
                first_arrival=min(earlier.first_arrival, found.first_arrival),
            )
    return changed


async def _finish_round(
    connection: Any, progress: BankProgress, watermark: datetime, commit_grace_seconds: int
) -> None:
    """
    Notes that the bank has been scored up to the watermark, and from which row id the next round has to look.

    A row can become visible later than a row with a higher id, because its transaction took longer. The watermark
    allows for that with commit_grace: a transaction is over within that time. So a row that arrived more than
    commit_grace before the watermark got its id before any row that is still to come, and everything up to that id
    can be left out from now on.
    """
    settled = watermark - timedelta(seconds=commit_grace_seconds)
    for feed in FEEDS:
        newest = await connection.fetchval(
            f"SELECT max(f.id) FROM {feed.table} f WHERE f.bank_id = $1 AND f.id > $2 AND {feed.arrival} <= $3",
            progress.bank_id,
            progress.finished_ids.get(feed.table, 0),
            settled,
        )
        if newest is not None:
            progress.finished_ids[feed.table] = newest
    progress.scored_through = watermark


def _moment_to_score(
    redis_client: Any, run_id: str, bank_id: str, account_id: str, event_time: datetime, key_prefix: str
) -> datetime:
    """The later of the new event and the account's newest live score, so a late event also reaches the newest score."""
    newest = newest_live_moment(redis_client, run_id, bank_id, account_id, key_prefix)
    return event_time if newest is None else max(event_time, newest)


async def rescore_changed_accounts(
    connection: Any,
    redis_client: Any,
    *,
    run_id: str,
    progress: BankProgress,
    scorer: PayeeRiskScorer,
    settings: AccountFeaturesSettings,
    kept_scores: int,
    rules_config: RulesConfig | None = None,
    run_scoped_watermarks: bool = False,
    on_scores_stored: ScoresStored | None = None,
) -> int:
    """
    Purpose:
        One round for one bank: finds the changed accounts, scores them and stores the scores.

    Inputs:
        connection, redis_client: The bank's rows and the account state made from them.
        run_id: The run.
        progress: How far the bank has been scored. It is moved on only when the whole round worked.
        scorer: The account model.
        settings: Account feature settings.
        kept_scores: How many live scores one account keeps.
        rules_config: Serving rules; defaults to the frozen tuned serving rules.
        run_scoped_watermarks: False (a live plant) reads the bank's shared watermark, the one payment decisions read.
            True (a run on its own world clock) reads the run's own.
        on_scores_stored: Told about every stored batch, for the metrics. None (the default) changes nothing. The first
            round after a start is not reported: it scores every account again, and old events are not a delay.

    Returns:
        The number of accounts that got a new score. 0 when the watermark has not moved.

    Side effects / errors:
        Writes live scores, one model batch after the other. A round that fails half-way is done again in full, which
        writes the same scores once more. Raises what the scorer, Redis and Postgres raise.
    """
    bank_id = progress.bank_id
    watermark = get_bank_watermark(redis_client, bank_id, run_id=run_id if run_scoped_watermarks else None)
    if watermark is None or (progress.scored_through is not None and watermark <= progress.scored_through):
        return 0

    changed = await find_changed_accounts(connection, run_id, progress, watermark)
    due = sorted(changed.items())
    is_first_round = progress.scored_through is None
    max_batch = load_triton_account_max_batch_size()
    for start in range(0, len(due), max_batch):
        batch = due[start : start + max_batch]
        moments: Mapping[str, datetime] = {
            account_id: _moment_to_score(
                redis_client, run_id, bank_id, account_id, change.event_time, settings.key_prefix
            )
            for account_id, change in batch
        }
        scored = await score_accounts_at(
            redis_client,
            run_id=run_id,
            bank_id=bank_id,
            moments=moments,
            arrival_cutoff=watermark,
            scorer=scorer,
            settings=settings,
            rules_config=rules_config,
        )
        for account in scored:
            risk = AccountRisk(moments[account.account_id], account.raw_score, account.rules_fired)
            write_live_risk(
                redis_client, run_id, bank_id, account.account_id, risk,
                kept_scores=kept_scores, key_prefix=settings.key_prefix,
            )
        if on_scores_stored is not None and not is_first_round:
            stored_at = await connection.fetchval("SELECT clock_timestamp()")
            on_scores_stored(stored_at, [change.first_arrival for _, change in batch])
        # Lets the payment consumer and the pollers of the same process take their turn between two batches.
        await asyncio.sleep(0)
    await _finish_round(connection, progress, watermark, settings.commit_grace)
    return len(changed)


async def run_live_account_risk(
    connection: Any,
    redis_client: Any,
    *,
    run_id: str,
    banks: list[str],
    scorer: PayeeRiskScorer,
    settings: AccountFeaturesSettings,
    pause_seconds: float,
    kept_scores: int,
    stop_event: asyncio.Event,
    rules_config: RulesConfig | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    progress: dict[str, BankProgress] | None = None,
    on_scores_stored: Callable[[str, datetime, list[datetime]], None] | None = None,
    heartbeat_seconds: int | None = None,
) -> None:
    """
    Purpose:
        Keeps the live scores of every bank up to date until the stop event is set.

    Inputs:
        As for rescore_changed_accounts, and:
        banks: The banks to score, one after the other.
        pause_seconds: How long to wait between two rounds.
        stop_event: The loop ends once this is set.
        sleep: The waiting function; tests pass their own.
        progress: Where to keep how far each bank is, so that the lag metrics can read it too. By default the job keeps
            it to itself.
        on_scores_stored: Told the bank, the database's clock and the arrivals after every stored batch.
        heartbeat_seconds: How long one sign of life lasts (features/live_scoring_status.py). None leaves none.

    Side effects / errors:
        Writes live scores. A model server that does not answer is logged and tried again. Other errors are passed on.
    """
    watched = _WatchedScorer(scorer)
    if progress is None:
        progress = {bank_id: BankProgress(bank_id) for bank_id in banks}

    def leave_heartbeat(state: Literal["writing", "model_down"]) -> None:
        """Shows the API that this job is alive."""
        if heartbeat_seconds is not None:
            note_live_scoring(redis_client, state, heartbeat_seconds)

    # Each score call is a sign of life as well: the first round after a start can take minutes.
    watched.on_answer = lambda: leave_heartbeat("writing")
    while not stop_event.is_set():
        for bank_id in banks:
            try:
                scored = await rescore_changed_accounts(
                    connection, redis_client, run_id=run_id, progress=progress[bank_id], scorer=watched,
                    settings=settings, kept_scores=kept_scores, rules_config=rules_config,
                    on_scores_stored=None if on_scores_stored is None else partial(on_scores_stored, bank_id),
                )
            except ModelServerError as error:
                logger.warning(
                    "live account risk for run %s bank %s: no answer from the model server, trying again: %s",
                    run_id, bank_id, error,
                )
                leave_heartbeat("model_down")
                continue
            leave_heartbeat("writing")
            if scored:
                logger.info("live account risk for run %s bank %s: %d accounts scored", run_id, bank_id, scored)
        await sleep(pause_seconds)
