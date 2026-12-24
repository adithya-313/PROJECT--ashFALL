# File: showcase/level_23_d.py
# Purpose: The Level 23 part d showcase: what the pipeline says it has read is true, a complaint leads to one and the
#          same trace however it came in, and a decision remembers the score it was made with.
"""
WHAT: Four checks. Two need only Postgres and always run: a backlog that is larger than one batch, and one complaint
sent over HTTP and in-process. The other two replay a SIMULATED world through Kafka, one of them with the model on
Triton. FULL mode runs them and writes reports/showcase/level_23/part_d/evidence.json; QUICK mode reads that file and
refuses it when a file it covers has changed.

WHY: Load tests, AI and evaluation are built on these facts. A score made while rows were still waiting looks exactly
like a good one, so nobody would notice later.
"""

from __future__ import annotations

import os
import platform
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import asyncpg
import fakeredis
import orjson

from api.v1.bank_clients import SignedHttpBankClient
from api.v1.bank_service import InProcessBankClient
from core.config import config
from core.event_clock import ManualClock
from evaluation.ledger_in_memory import LedgerBook
from features.account_keys import get_default_settings
from features.account_labels import apply_complaints_since, apply_feedback_since
from features.account_stream import apply_account_events_since, apply_withdrawals_since
from features.account_summaries import IST
from features.ingest_watermark import get_bank_watermark, record_payment_watermark
from features.live_account_risk import BankProgress, rescore_changed_accounts
from features.live_risk_store import read_live_risk
from replay.dataset_builder import WorldExtract, build_dataset, extract_world
from replay.engine_day import run_engine_day
from showcase.framework import PASS, CheckDefinition, CheckOutcome
from showcase.isolation import cleanup_workspace, create_workspace, get_showcase_database_url
from showcase.level_14 import _in_process_bank_app
from showcase.level_16_support import host_redis_factory, host_side_redis_url
from showcase.level_22_u import file_sha256, is_quick
from showcase.level_23_banks import START, THEFT, Banks, ref
from showcase.level_23_c import judge_switched_on, the_day
from showcase.level_23_checks import require, setting
from showcase.level_23_live_day import DayOutcome, record_world

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
EVIDENCE_PATH: Path = REPO_ROOT / "reports" / "showcase" / "level_23" / "part_d" / "evidence.json"
RUN_COMMAND = "python -m showcase --level 23 --part d"
CHECK_IDS: tuple[str, ...] = ("23d-3", "23d-4")
#: The files the evidence speaks for: the two recorded checks and what they run.
COVERED_FILES: tuple[str, ...] = (
    "showcase/level_23_d.py",
    "showcase/level_23_c.py",
    "showcase/level_23_live_day.py",
    "showcase/fixtures/level_23/gang_same_day_complaint.yaml",
    "replay/engine_day.py",
    "replay/runner.py",
    "replay/dataset_builder.py",
    "api/v1/bank_service.py",
    "features/account_stream.py",
    "features/account_labels.py",
    "features/ingest_watermark.py",
    "features/live_account_risk.py",
    "features/live_risk_store.py",
    "features/payee_risk_store.py",
    "decisions/action_cases.py",
    "decisions/action_store.py",
    "decisions/trace_actions.py",
)
BANK = "bank_0"
BACKLOG_RUN = "66db9aa439b092ee"
NOON = datetime(2026, 9, 5, 12, 0, tzinfo=IST)
POLLERS: tuple[Callable[..., Awaitable[int]], ...] = (
    apply_account_events_since, apply_withdrawals_since, apply_feedback_since, apply_complaints_since
)

_RECORDS: dict[str, dict[str, Any]] = {}


class RowSum:
    """
    Stands in for the account model where the check is about WHEN an account is scored, not how risky it is. Its score
    changes with the values of the row, so a score made from half the facts would be another number.
    """

    async def score(self, rows: list[list[float]]) -> list[float]:
        """One number between 0 and 1 per row."""
        totals = [sum((place + 1) * value for place, value in enumerate(row) if value == value) for row in rows]
        return [abs(total) % 1000 / 1000 for total in totals]


class SlowPipeline:
    """The four pollers and live scoring of one bank, driven pass by pass so that every state can be looked at."""

    def __init__(self, connection: asyncpg.Connection) -> None:
        """Starts with nothing read and an empty Redis."""
        self.connection, self.redis = connection, fakeredis.FakeRedis()
        self.settings = get_default_settings()
        self.cursors = [0] * len(POLLERS)
        self.progress = BankProgress(BANK)

    async def one_pass(self, now: datetime) -> int:
        """One pass of every poller, then one round of live scoring. Returns how many accounts got a score."""
        for place, poller in enumerate(POLLERS):
            self.cursors[place] = await poller(
                self.connection, self.redis, settings=self.settings, bank_id=BANK, after_id=self.cursors[place],
                clock=ManualClock(now), run_id=BACKLOG_RUN,
            )
        # No payment is waiting, so the payment consumer is up to date.
        grace = timedelta(seconds=self.settings.commit_grace)
        record_payment_watermark(self.redis, 0, int((now - grace).timestamp()), run_id=BACKLOG_RUN)
        return await rescore_changed_accounts(
            self.connection, self.redis, run_id=BACKLOG_RUN, progress=self.progress, scorer=RowSum(),
            settings=self.settings, kept_scores=config.live_account_risk_kept_scores, run_scoped_watermarks=True,
        )

    def watermark(self) -> datetime | None:
        """Up to where the bank's data has been read, by its own word."""
        return get_bank_watermark(self.redis, BANK, run_id=BACKLOG_RUN)

    def score_of(self, account: str) -> Any:
        """The account's newest live score."""
        return read_live_risk(self.redis, BACKLOG_RUN, BANK, account, NOON + timedelta(days=1))


async def check_backlog(workspace: Any) -> CheckOutcome:
    """23d-1 edge: the pipeline starts with a backlog. The watermark waits, and no account is scored too early."""
    connection, waiting = workspace.connection, int(setting("backlog_rows"))
    accounts = [f"acc_{number:04d}" for number in range(waiting)]
    await connection.executemany(
        "INSERT INTO bank_account_events (bank_id, event_id, account_id, kind, event_time, details, arrival_time) "
        "VALUES ($1, $2, $3, 'sim_swap', $4, '{}'::jsonb, $4)",
        [(BANK, f"{BACKLOG_RUN}-{number}", account, NOON) for number, account in enumerate(accounts)],
    )
    last_id = await connection.fetchval("SELECT max(id) FROM bank_account_events")
    now = NOON + timedelta(minutes=1)
    slow = SlowPipeline(connection)
    waited = scored = 0
    while slow.cursors[0] < last_id:
        scored = await slow.one_pass(now)
        if slow.cursors[0] < last_id:
            waited += 1
            require(slow.watermark() is None, f"the watermark moved with rows after id {slow.cursors[0]} unread")
            require(scored == 0, f"{scored} accounts were scored while rows were waiting")
    require(waited > 1, f"only {waited} passes had to wait, so this was no backlog")
    expected = now - timedelta(seconds=slow.settings.commit_grace)
    require(slow.watermark() == expected, f"the watermark did not catch up: {slow.watermark()}")
    require(scored == waiting, f"{scored} of {waiting} accounts were scored after the backlog")

    # The same rows read again from the start, with the watermark only looked at when everything has been read.
    again = SlowPipeline(connection)
    while again.watermark() is None:
        await again.one_pass(now)
    different = [account for account in accounts if slow.score_of(account) != again.score_of(account)]
    require(not different, f"{len(different)} scores depend on the backlog, first {different[:1]}")
    return CheckOutcome(
        f"{waiting} rows waiting: watermark still for {waited} passes, 0 early scores, then {scored} accounts scored",
        {"rows_waiting": waiting, "passes_that_waited": waited, "scored_during_backlog": 0, "scored_after": scored},
    )


async def two_banks(owner: asyncpg.Connection, pool: asyncpg.Pool) -> Banks:
    """Sita at bank_0 pays a mule at bank_1, who passes half of the money on to a second mule there."""
    banks = Banks(owner, pool, fakeredis.FakeRedis())
    home = LedgerBook(START, {"sita": 9_000_000}, bank="bank_0")
    home.pay_away(0, THEFT, "sita", 5_000_000, "bank_1")
    away = LedgerBook(START, {"mule-1": 0, "mule-2": 0}, bank="bank_1")
    away.pay_in(0, THEFT, "mule-1", 5_000_000, "bank_0")
    away.pay(10, ref("a"), "mule-1", "mule-2", 2_500_000)
    await banks.load(home, {"sita": float(setting("genuine_score"))})
    await banks.load(away, {"mule-1": float(setting("mule_score")), "mule-2": float(setting("mule_score"))})
    return banks


async def traces_of(banks: Banks) -> list[dict[str, Any]]:
    """Every trace, without its row number and the database's own clock."""
    rows = await banks.rows("SELECT * FROM traces ORDER BY bank_id, id")
    return [{name: value for name, value in row.items() if name not in ("id", "created_at")} for row in rows]


async def check_both_ways(workspace: Any) -> CheckOutcome:
    """23d-2 consistency: one complaint, sent over HTTP and in-process, gives one identical trace."""
    body = orjson.dumps({
        "complaint_id": "both-ways", "complainant_account": "sita", "reported_account": "mule-1",
        "reported_bank_id": "bank_1", "payment_ids": [THEFT], "claimed_type": "investment",
        "received_at": (START + timedelta(hours=1)).isoformat(),
    })
    other = await create_workspace()
    switch = config.money_tracer_enabled
    try:
        async with _in_process_bank_app(workspace, BANK) as (http, api_key, clock, pool), asyncpg.create_pool(
            other.dsn, min_size=1, max_size=3, server_settings={"search_path": other.schema_name}
        ) as other_pool:
            over_http, in_process = await two_banks(workspace.connection, pool), await two_banks(
                other.connection, other_pool
            )
            config.money_tracer_enabled = True
            await SignedHttpBankClient(http, BANK, api_key, clock).post("/v1/complaints", body, "idem_both_ways_0001")
            # The environment now says off, so the second trace can only come from the client's own option.
            config.money_tracer_enabled = False
            client = InProcessBankClient(other_pool, BANK, clock, trace_complaints=True)
            await client.post("/v1/complaints", body, "idem_both_ways_0001")
            await over_http.settle()
            await in_process.settle()
            first, second = await traces_of(over_http), await traces_of(in_process)
    finally:
        config.money_tracer_enabled = switch
        await cleanup_workspace(other)
    require([trace["status"] for trace in first] == ["complete", "complete"], f"the traces are not complete: {first}")
    require(first == second, "the trace depends on how the complaint came in")
    return CheckOutcome(
        f"{len(first)} traces at 2 banks, identical over HTTP and in-process",
        {"traces": len(first), "banks": [trace["bank_id"] for trace in first]},
    )


@contextmanager
def everything_left_on() -> Iterator[None]:
    """
    Gives the world a fixed code version, and leaves both Level 23 switches on in the environment's settings. A replay
    must not notice them: only its own options count.
    """
    saved = os.environ.get("ASHFALL_CODE_VERSION"), config.money_tracer_enabled, config.live_account_risk_enabled
    os.environ["ASHFALL_CODE_VERSION"] = setting("dataset_code_version")
    config.money_tracer_enabled = config.live_account_risk_enabled = True
    try:
        yield
    finally:
        version, config.money_tracer_enabled, config.live_account_risk_enabled = saved
        if version is None:
            del os.environ["ASHFALL_CODE_VERSION"]
        else:
            os.environ["ASHFALL_CODE_VERSION"] = version


async def full_d3() -> CheckOutcome:
    """23d-3 consistency: with every option off, the replayed dataset has the hash it had before Level 23d."""
    extracts: list[WorldExtract] = []
    with everything_left_on():
        recorded, feed = record_world()

        async def keep_the_tables(context: Any) -> None:
            """Reads the run's tables before its workspace is removed."""
            flags = {
                "decisions_per_event_payment": True,
                "registry_wired": context.registry_wired,
                "registry_wired_reason": context.registry_wired_reason,
            }
            extracts.append(await extract_world(context, recorded, flags))

        await run_engine_day(
            recorded, feed, database_url=get_showcase_database_url(), base_redis_url=host_side_redis_url(),
            redis_client_factory=host_redis_factory, before_drop_hook=keep_the_tables,
        )
    [extract] = extracts
    end = datetime(2027, 1, 1, tzinfo=timezone.utc)
    manifest = build_dataset(extracts, split=extract.split, cutoff=end, code_version="part d").manifest
    numbers = {
        "content_hash": manifest["content_hash"], "row_counts": manifest["row_counts"],
        "complaints_traced": manifest["complaints_traced"],
    }
    judge_dataset(numbers)
    return CheckOutcome(f"{numbers['content_hash'][:12]}, {numbers['row_counts']['payments']} payments", numbers)


def judge_dataset(numbers: dict[str, Any]) -> None:
    """The dataset is the one from before Level 23d, and its manifest says that no complaint was traced."""
    expected = setting("dataset_content_hash")
    require(numbers["complaints_traced"] is False, "the replay traced complaints although nobody asked for it")
    require(numbers["content_hash"] == expected, f"the dataset hash is {numbers['content_hash']}, not {expected}")


async def full_d4() -> CheckOutcome:
    """23d-4 normal: the part c day through the shared runner; its stored decision names the score it used."""
    day = await the_day(live_scores=True)
    judge_source(day)
    return CheckOutcome(f"decision made with the {day.risk_source} score of {day.risk_scored_at}", day.as_numbers())


def judge_source(day: DayOutcome) -> None:
    """The day still holds the money, and the decision names the very score that was there before the complaint."""
    judge_switched_on(day)
    assert day.accused_live_score is not None
    require(day.risk_source == "live", f"the decision says its score came from {day.risk_source!r}")
    require(day.risk_scored_at == day.accused_live_score["moment"], f"the decision says {day.risk_scored_at}")


def write_evidence() -> None:
    """Writes the evidence of a run in which both recorded checks passed. Otherwise the old record stays."""
    if any(_RECORDS.get(check_id, {}).get("status") != PASS for check_id in CHECK_IDS):
        return
    document = {
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "recorded_on": platform.platform(),
        "simulated": True,
        "checks": _RECORDS,
        "inputs_sha256": {name: file_sha256(REPO_ROOT / name) for name in COVERED_FILES},
    }
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PATH.write_bytes(orjson.dumps(document, option=orjson.OPT_INDENT_2) + b"\n")


def read_evidence(check_id: str) -> CheckOutcome:
    """The committed record of a check, judged again by the rules of a fresh run and refused when the code changed."""
    require(EVIDENCE_PATH.is_file(), f"{EVIDENCE_PATH} is missing; run {RUN_COMMAND}")
    document = orjson.loads(EVIDENCE_PATH.read_bytes())
    record = document["checks"].get(check_id, {})
    require(record.get("status") == PASS, f"the evidence has no passed run of {check_id}")
    recorded = document["inputs_sha256"]
    # Our own list is walked, not the recorded one, so evidence that skipped a file cannot pass.
    changed = [name for name in COVERED_FILES if recorded.get(name) != file_sha256(REPO_ROOT / name)]
    require(not changed, f"changed since the evidence was recorded, run {RUN_COMMAND} again: {changed}")
    if check_id == "23d-3":
        judge_dataset(record["numbers"])
    else:
        judge_source(DayOutcome(**record["numbers"]))
    return CheckOutcome(f"recorded {document['recorded_at'][:10]}: {record['key_number']}", record["numbers"])


def checked(check_id: str, full: Callable[[], Awaitable[CheckOutcome]]) -> Callable[[Any], Awaitable[CheckOutcome]]:
    """Wraps a recorded check: quick mode reads the evidence, and a full pass is written down."""

    async def run(workspace: Any) -> CheckOutcome:
        """Runs the check in the mode the showcase was started in."""
        del workspace
        if is_quick():
            return read_evidence(check_id)
        outcome = await full()
        _RECORDS[check_id] = {"status": PASS, "key_number": outcome.key_number, "numbers": outcome.evidence}
        write_evidence()
        return outcome

    return run


def get_checks() -> list[CheckDefinition]:
    """Returns the four part d checks."""
    return [
        CheckDefinition(
            name="23d-1 a backlog larger than one batch",
            kind="edge",
            proves="While rows are waiting the watermark stands still and no account is scored. Then it catches up, "
            "and every score equals the one made without a backlog.",
            run=check_backlog,
            likely_cause="A poller moves its watermark after a full batch.",
            where_to_look="features/ingest_watermark.py (watermark_after_poll)",
            part="d",
        ),
        CheckDefinition(
            name="23d-2 one complaint over HTTP and in-process",
            kind="consistency",
            proves="Both ways store the same traces, although the environment's switch was off for the second.",
            run=check_both_ways,
            likely_cause="One of the two ways no longer goes through store_complaint.",
            where_to_look="api/v1/bank_service.py (store_complaint), api/v1/bank_router.py",
            part="d",
        ),
        CheckDefinition(
            name="23d-3 a replayed dataset has not changed",
            kind="consistency",
            proves="With every option off, the dataset of the part c world has the hash it had before Level 23d, even "
            "with both switches left on in the environment.",
            run=checked("23d-3", full_d3),
            likely_cause="The replay reads a setting it must not read, or a poller applies other rows than before.",
            where_to_look="replay/runner.py, replay/engine_day.py, features/account_stream.py",
            part="d",
        ),
        CheckDefinition(
            name="23d-4 a decision names the score it was made with",
            kind="normal",
            proves="The day of part c runs through the shared engine-day runner, and the stored lien decision says "
            "that it used the live score of 12:51.",
            run=checked("23d-4", full_d4),
            likely_cause="The source of the score is lost between the store, the case and the decision.",
            where_to_look="features/live_risk_store.py, decisions/action_cases.py, decisions/action_store.py",
            part="d",
        ),
    ]
