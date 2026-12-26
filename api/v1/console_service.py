# File: api/v1/console_service.py
# Purpose: The read-only database work behind the demo console (/v1/console/...).
#
# What this file is for, in plain English:
#   The console shows a bank what its own stored decisions say. It never writes anything. Every function here
#   takes an already bank-scoped connection (see api/v1/bank_scope.py), so PostgreSQL row-level security is what
#   guarantees a bank can only see its own rows; the functions also name the bank in each WHERE clause, so the
#   isolation holds twice over.
#
# Where the data comes from:
#   bank_decision_requests  one row per decision: the request JSONB, the answer, the path, the scores, the reasons.
#   feature_log             the stored stage times of a decision, joined on (bank_id, payment_id). Migration 0021
#                           adds stage_times_ms to this table (migrations/0021_allows_scored_decisions.sql:47).
#   transactions            one row per payment side, used for the RECEIVED points of an account page.
#   labels                  the fraud labels this bank holds for an account.
#
# Times: every time returned to the console is converted to IST with the shared zone from core/event_clock.py and
# serialised as an ISO-8601 string with its +05:30 offset. No time is ever returned naive, and no time is guessed.

from __future__ import annotations

import functools
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import asyncpg
import orjson
import yaml

from api.v1.bank_scope import load_known_banks
from api.v1.console_model_facts import operating_points, score_readers
from api.v1.console_models import (
    AccountLabel,
    AccountPoint,
    AccountResponse,
    AccountRiskHistory,
    ActionDecision,
    ActionDetail,
    ActionList,
    ActionSummary,
    ActionTotals,
    Appeal,
    ApprovalItem,
    ApprovalList,
    ApprovalTask,
    Candidate,
    CandidateFormula,
    DecisionCountSlice,
    DecisionCountsResponse,
    DecisionDetail,
    DecisionList,
    DecisionSummary,
    ModelCards,
    ModelResponse,
    ModelThresholds,
    OverviewResponse,
    StageGroup,
    StageTime,
    WhatIfSwitch,
)
from api.v1.decision_scoring import DECISION_SCORING_MODES, DECISION_THRESHOLDS
from api.v1.errors import ApiError
from core.config import config
from core.decision_spans import (
    ACTION,
    FEATURE_COMPUTE,
    FEATURE_LOG_WRITE,
    MODEL_SCORING,
    PAYEE_RISK_READ,
    REGISTRY_WAIT,
    STAGE_NAMES,
)
from core.event_clock import IST
from decisions.action_chooser import money_at_risk, restricted_share
from decisions.action_config import DEFAULT_COSTS_PATH, DecisionCosts, load_decision_costs
from decisions.action_store import costs_file_sha256

#: The two buckets a stage is reported in. Stages that wait on another service are one bucket; the stages this
#: code base runs itself are the other.
WAITING_ON_OTHERS: StageGroup = "waiting_on_others"
OWN_CODE: StageGroup = "own_code"

#: Every stage constant from core/decision_spans.py mapped to the bucket it is reported in. The unit test
#: tests/unit/test_console_stage_groups.py proves every constant is here, so a new stage cannot be added and
#: silently left out.
STAGE_GROUPS: dict[str, StageGroup] = {
    REGISTRY_WAIT: WAITING_ON_OTHERS,
    PAYEE_RISK_READ: WAITING_ON_OTHERS,
    MODEL_SCORING: WAITING_ON_OTHERS,
    FEATURE_COMPUTE: OWN_CODE,
    FEATURE_LOG_WRITE: OWN_CODE,
    ACTION: OWN_CODE,
}

#: How many points of one account series the page returns. Older points are left out and the page says so.
MAX_ACCOUNT_POINTS = 2000
#: How many labels and how many recent payments the account page returns.
MAX_LABELS = 200
RECENT_PAYMENT_LIMIT = 20

#: The Level 18 saved files the model page returns unchanged. Each one is shaped {data, manifest, simulated}.
CONSOLE_REPORT_DIR = Path(__file__).resolve().parents[2] / "reports" / "level_18" / "console"
MODEL_CARD_DIR = Path(__file__).resolve().parents[2] / "reports" / "level_18" / "model_cards"

#: Report name -> file name under CONSOLE_REPORT_DIR.
CONSOLE_REPORT_FILES: dict[str, str] = {
    "comparison": "comparison.json",
    "calibration": "calibration.json",
    "hidden_depth": "hidden_depth.json",
    "reason_codes": "reason_codes.json",
}

#: Model card name -> file name under MODEL_CARD_DIR.
MODEL_CARD_FILES: dict[str, str] = {
    "payment": "mule_payment_xgb.json",
    "account": "mule_account_xgb.json",
}

#: Where the what-if switches are defined.
CONSOLE_WHAT_IF_SWITCHES_PATH = Path(__file__).resolve().parents[2] / "config" / "console_what_if_switches.yaml"


def _explanation_status() -> dict[str, Any]:
    """Lazy import to avoid a circular import with console_explain."""
    from api.v1 import console_explain

    return console_explain.get_explanation_status()


def switches_for_features(feature_names: list[str] | tuple[str, ...]) -> list[WhatIfSwitch]:
    """Return the committed switches whose feature the given model uses."""
    feature_set = set(feature_names)
    result: list[WhatIfSwitch] = []
    for entry in load_console_what_if_switches():
        if entry["feature"] in feature_set:
            result.append(
                WhatIfSwitch(
                    feature=entry["feature"],
                    label=entry["label"],
                    change=entry["change"],
                )
            )
    return result


def load_console_what_if_switches() -> list[dict[str, Any]]:
    """Read the committed what-if switch mapping from YAML."""
    if not CONSOLE_WHAT_IF_SWITCHES_PATH.is_file():
        return []
    raw = yaml.safe_load(CONSOLE_WHAT_IF_SWITCHES_PATH.read_text(encoding="utf-8"))
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("console_what_if_switches.yaml must be a list of switch entries")
    switches: list[dict[str, Any]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise ValueError("each what-if switch must be a mapping")
        switches.append(
            {
                "feature": str(entry["feature"]),
                "label": str(entry["label"]),
                "change": str(entry["change"]),
            }
        )
    return switches


def require_known_bank(bank_id: str) -> None:
    """
    WHAT: Refuses a bank id that is not in config/bank_api.yaml.

    WHY: The console is a local demo and the bank comes from the URL, so an unknown bank must be answered with
    a 404 instead of reaching the database at all. 404 is also what a bank gets when it asks for another bank's
    payment or account, so an unknown bank learns nothing extra about what exists.

    Args:
        bank_id: The bank id taken from the URL path.

    Raises:
        ApiError: 404 "bank_not_found" when the id is not one of the configured banks.
    """
    if bank_id not in load_known_banks():
        raise ApiError(404, "bank_not_found", "Bank not found")


def to_ist_iso(moment: datetime) -> str:
    """
    WHAT: Converts a stored timestamp to an ISO-8601 string in IST.

    WHY: Ground Rule 30 requires an explicit IST offset on every time shown to a person, so a client never has to
    guess the timezone. core/event_clock.py owns the IST zone object, and this function reuses it rather than
    writing a second conversion.

    Args:
        moment: A timezone-aware timestamp read from the database.

    Returns:
        The same moment as text, for example "2026-10-28T11:30:00+05:30".

    Raises:
        ValueError: If the moment is naive, because a naive time would be silently read as local time.
    """
    if moment.tzinfo is None:
        raise ValueError(f"a console time must be timezone-aware, got {moment!r}")
    return moment.astimezone(IST).isoformat()


def stage_group(name: str) -> StageGroup:
    """
    WHAT: Returns the bucket a decision stage is reported in.

    WHY: The console separates the time this code base spends itself from the time it spends waiting on other
    services. An unknown stage name must fail loudly: dropping it would make the console show a total it cannot
    explain.

    Args:
        name: A stage name, expected to be the constant from core/decision_spans.py.

    Returns:
        "waiting_on_others" or "own_code".

    Raises:
        ValueError: If the name is not one of the stored stage constants.
    """
    if name not in STAGE_GROUPS:
        raise ValueError(f"unknown decision stage {name!r}")
    return STAGE_GROUPS[name]


def parse_stage_times(raw: Any) -> dict[str, float] | None:
    """
    WHAT: Reads the stage_times_ms JSONB column into a {stage: milliseconds} dictionary.

    WHY: asyncpg hands JSONB back as text, and an old row (or a decision with spans switched off) has NULL there.
    Both are normal, so both become None. A stage name that is not a known constant is an error, never a row that
    is quietly ignored.

    Args:
        raw: The column value: None, a dict, or JSON text.

    Returns:
        The stage times, or None when the column is NULL.

    Raises:
        ValueError: If the text is not a JSON object, or it names a stage this code does not know.
    """
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)):
        loaded = orjson.loads(raw)
    elif isinstance(raw, dict):
        loaded = dict(raw)
    else:
        raise ValueError(f"stage_times_ms must be a JSON object, got {type(raw).__name__}")
    if not isinstance(loaded, dict):
        raise ValueError(f"stage_times_ms must be a JSON object, got {type(loaded).__name__}")
    stage_times: dict[str, float] = {}
    for name, milliseconds in loaded.items():
        # Fails loudly on an unknown stage, exactly like stage_group().
        stage_group(name)
        stage_times[name] = float(milliseconds)
    return stage_times


def stage_times_list(stage_times: dict[str, float] | None) -> list[StageTime] | None:
    """
    WHAT: Turns the stored stage times into the ordered list the console shows.

    WHY: JSONB does not keep the order keys were written in, so the order comes from the stage constants
    themselves (core/decision_spans.STAGE_NAMES), which lists the stages in the order the decision path runs them.
    A decision with no stage times keeps None here, so the console shows "not recorded" rather than an empty list.

    Args:
        stage_times: The parsed stage times, or None.

    Returns:
        One StageTime per stored stage, in run order, or None when there are none.

    Raises:
        ValueError: If a stored stage is not a known constant (raised by stage_group()).
    """
    if stage_times is None:
        return None
    ordered: list[StageTime] = []
    for name in STAGE_NAMES:
        if name not in stage_times:
            continue
        ordered.append(StageTime(name=name, group=stage_group(name), ms=stage_times[name]))
    return ordered


def measured_stage_ms(stage_times: dict[str, float] | None) -> float | None:
    """
    WHAT: Sums the stored stage times of one decision.

    WHY: The console needs one number per decision for its list and its percentiles. It is named
    measured_stage_ms because it is a measurement of the stored stages, not a claim about the payment's total
    latency: a decision with no stored stages answers None, never 0 and never an estimate.

    Args:
        stage_times: The parsed stage times, or None.

    Returns:
        The sum of the stored stage times in milliseconds, or None when there are none.
    """
    if stage_times is None:
        return None
    return sum(stage_times.values())


def nearest_rank(sorted_values: list[float], percentile: float) -> float | None:
    """
    WHAT: Picks one value from an already sorted list by the nearest-rank rule.

    WHY: Nearest-rank always returns a value that was really measured, which is what the architect asked for: the
    rank is ceil(percentile * n) counted from 1, so p95 of 19 values is the 19th value and p95 of 20 values is the
    20th. Interpolating between two measurements, as percentile_cont does, would report a number that never
    happened.

    Args:
        sorted_values: The measured values, ascending. Must not be empty.
        percentile: A fraction between 0 and 1, for example 0.5 for p50.

    Returns:
        The chosen value, or None when the list is empty.

    Raises:
        ValueError: If the percentile is outside 0..1.
    """
    if percentile < 0.0 or percentile > 1.0:
        raise ValueError(f"percentile must be between 0 and 1, got {percentile}")
    if not sorted_values:
        return None
    rank = math.ceil(percentile * len(sorted_values))
    # Guard the bottom: ceil(0.0 * n) is 0, and the rank is 1-based.
    index = max(rank, 1) - 1
    return sorted_values[index]


def jsonb_list(raw: Any) -> list[str] | None:
    """
    WHAT: Reads a JSONB column that holds a list of strings.

    WHY: reason_codes arrives as JSON text from asyncpg and is NULL for an unscored decision. Both are normal, so
    NULL becomes None; a value that is not a list is an error, because the console must not invent reasons.

    Args:
        raw: The column value: None, a list, or JSON text.

    Returns:
        The list of reason codes, or None when the column is NULL.

    Raises:
        ValueError: If the value is not a JSON array.
    """
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)):
        loaded = orjson.loads(raw)
    else:
        loaded = raw
    if not isinstance(loaded, list):
        raise ValueError(f"expected a JSON array, got {type(loaded).__name__}")
    return [str(item) for item in loaded]


# --- Shared SQL -----------------------------------------------------------------------------------------------
# The decision rows the list, the detail page, the overview and the account page all start from. The feature_log
# row is joined with LATERAL so a payment keeps exactly one decision row even if its feature row was written more
# than once (feature_log's primary key includes decision_time, so more than one row is possible): the newest
# feature row wins.
DECISION_COLUMNS = """
    d.payment_id,
    (d.request->>'event_time')::timestamptz AS event_time,
    (d.request->>'amount_paise')::bigint AS amount_paise,
    d.request->>'sender_account_id' AS sender_account_id,
    d.request->>'receiver_vpa' AS receiver_vpa,
    d.decision,
    d.decision_path,
    d.score_raw,
    d.score_calibrated,
    d.mode,
    d.fallback_reason,
    d.reason_codes,
    stage.stage_times_ms
"""

DECISION_FROM = """
    FROM bank_decision_requests d
    LEFT JOIN LATERAL (
        SELECT feature.stage_times_ms
        FROM feature_log feature
        WHERE feature.bank_id = d.bank_id
          AND feature.payment_id = d.payment_id
        ORDER BY feature.decision_time DESC
        LIMIT 1
    ) stage ON TRUE
"""


def decision_summary_from_row(row: asyncpg.Record) -> DecisionSummary:
    """
    WHAT: Builds one list item from a stored decision row.

    Args:
        row: A row with the columns named in DECISION_COLUMNS.

    Returns:
        The decision as the console list shows it.
    """
    stage_times = parse_stage_times(row["stage_times_ms"])
    return DecisionSummary(
        payment_id=row["payment_id"],
        event_time=to_ist_iso(row["event_time"]),
        amount_paise=row["amount_paise"],
        sender_account_id=row["sender_account_id"],
        receiver_vpa=row["receiver_vpa"],
        decision=row["decision"],
        decision_path=row["decision_path"],
        score_raw=row["score_raw"],
        score_calibrated=row["score_calibrated"],
        measured_stage_ms=measured_stage_ms(stage_times),
    )


def decision_detail_from_row(row: asyncpg.Record) -> DecisionDetail:
    """
    WHAT: Builds one detail page from a stored decision row.

    Args:
        row: A row with the columns named in DECISION_COLUMNS.

    Returns:
        The decision with its reasons, mode and stored stage breakdown.
    """
    stage_times = parse_stage_times(row["stage_times_ms"])
    return DecisionDetail(
        payment_id=row["payment_id"],
        event_time=to_ist_iso(row["event_time"]),
        amount_paise=row["amount_paise"],
        sender_account_id=row["sender_account_id"],
        receiver_vpa=row["receiver_vpa"],
        decision=row["decision"],
        decision_path=row["decision_path"],
        score_raw=row["score_raw"],
        score_calibrated=row["score_calibrated"],
        measured_stage_ms=measured_stage_ms(stage_times),
        mode=row["mode"],
        reason_codes=jsonb_list(row["reason_codes"]),
        fallback_reason=row["fallback_reason"],
        stage_times=stage_times_list(stage_times),
    )


async def list_decisions(
    connection: asyncpg.Connection,
    bank_id: str,
    limit: int,
    before: datetime | None,
    decision: str | None = None,
) -> DecisionList:
    """
    WHAT: Reads one page of a bank's decisions, newest event time first.

    WHY: The console list must be bounded and stable while new decisions arrive, so it pages by event time rather
    than by offset. The "before" cursor is exclusive: the page starts at the first decision older than it.

    Args:
        connection: A bank-scoped connection (RLS active for bank_id).
        bank_id: The bank whose decisions are read.
        limit: How many decisions to return, 1..500 (the router enforces the range).
        before: Return only decisions whose event time is older than this, or None for the newest page.

    Returns:
        The page, with the limit and cursor it was read with.

    Raises:
        ApiError: 422 "invalid_cursor" if the cursor has no timezone.
    """
    if before is not None and before.tzinfo is None:
        raise ApiError(422, "invalid_cursor", "The before cursor must carry a timezone offset")

    rows = await connection.fetch(
        "SELECT "
        + DECISION_COLUMNS
        + DECISION_FROM
        + """
        WHERE d.bank_id = $1
          AND ($2::timestamptz IS NULL OR (d.request->>'event_time')::timestamptz < $2)
          AND ($4::text IS NULL OR d.decision = $4)
        ORDER BY (d.request->>'event_time')::timestamptz DESC, d.payment_id DESC
        LIMIT $3
        """,
        bank_id,
        before,
        limit,
        decision,
    )
    return DecisionList(
        bank_id=bank_id,
        limit=limit,
        before=None if before is None else to_ist_iso(before),
        decisions=[decision_summary_from_row(row) for row in rows],
    )


async def get_decision(
    connection: asyncpg.Connection,
    bank_id: str,
    payment_id: str,
    request: Any = None,
) -> DecisionDetail:
    """
    WHAT: Reads one decision of one bank.

    WHY: A bank asking for another bank's payment must get the same answer as a payment that does not exist, so
    the query filters by bank_id as well as relying on RLS, and a missing row is a 404.

    Args:
        connection: A bank-scoped connection (RLS active for bank_id).
        bank_id: The bank that is asking.
        payment_id: The payment the page is for.

    Returns:
        The decision detail.

    Raises:
        ApiError: 404 "decision_not_found" when this bank has no such decision.
    """
    row = await connection.fetchrow(
        "SELECT "
        + DECISION_COLUMNS
        + DECISION_FROM
        + """
        WHERE d.bank_id = $1
          AND d.payment_id = $2
        LIMIT 1
        """,
        bank_id,
        payment_id,
    )
    if row is None:
        raise ApiError(404, "decision_not_found", "Decision not found")
    detail = decision_detail_from_row(row)

    scorer = None
    if request is not None:
        app = getattr(request, "app", None)
        if app is not None:
            state = getattr(app, "state", None)
            if state is not None:
                scorer = getattr(state, "payment_scorer", None)
    if scorer is not None:
        feature_names = list(getattr(scorer, "feature_names", []))
        detail.model_features = feature_names
        detail.switches = switches_for_features(feature_names)
    else:
        detail.model_features = None
        detail.switches = []
    return detail


async def get_overview(
    connection: asyncpg.Connection,
    bank_id: str,
    window_minutes: int | None = None,
    window_seconds: int | None = None,
) -> OverviewResponse:
    """
    WHAT: Counts a bank's decisions by answer inside a time window and takes the stage-time percentiles.

    WHY: The console's first page answers "what has happened lately". The window is counted back from the bank's
    newest stored decision rather than from the wall clock: the demo reads decisions that were recorded by an
    earlier run, and a wall-clock window would show an empty page for every one of them. Ground Rule 30 also keeps
    the wall clock out of anything derived from event time.

    The percentiles are computed in Python by nearest-rank (see nearest_rank()), so each reported number is a
    value that was really measured. Only decisions with stored stage times take part, and when none do, both
    percentiles are null.

    Args:
        connection: A bank-scoped connection (RLS active for bank_id).
        bank_id: The bank whose decisions are counted.
        window_minutes: How far back from the newest decision to count, 1..1440, when minutes is used.
    window_seconds: How far back from the newest decision to count, 10..86400, when seconds is used.

    Returns:
        The counts, the recorded/not-recorded split and the two percentiles.
    """
    # Exactly one of the two window measures is used. Seconds take precedence when both are present, but the
    # router refuses that combination before calling here, so this is only a defensive normalisation.
    if window_seconds is not None:
        total_seconds = window_seconds
    elif window_minutes is not None:
        total_seconds = window_minutes * 60
    else:
        total_seconds = 30 * 60
        window_minutes = 30

    rows = await connection.fetch(
        """
        WITH bounds AS (
            SELECT max((request->>'event_time')::timestamptz) AS newest
            FROM bank_decision_requests
            WHERE bank_id = $1
        )
        SELECT d.decision, stage.stage_times_ms
        FROM bank_decision_requests d
        CROSS JOIN bounds
        LEFT JOIN LATERAL (
            SELECT feature.stage_times_ms
            FROM feature_log feature
            WHERE feature.bank_id = d.bank_id
              AND feature.payment_id = d.payment_id
            ORDER BY feature.decision_time DESC
            LIMIT 1
        ) stage ON TRUE
        WHERE d.bank_id = $1
          AND bounds.newest IS NOT NULL
          AND (d.request->>'event_time')::timestamptz > bounds.newest - ($2::int * interval '1 second')
        """,
        bank_id,
        total_seconds,
    )

    counts = {"allow": 0, "warn": 0, "hold": 0, "unscored": 0}
    measured_values: list[float] = []
    recorded = 0
    for row in rows:
        counts[row["decision"]] += 1
        stage_times = parse_stage_times(row["stage_times_ms"])
        milliseconds = measured_stage_ms(stage_times)
        if milliseconds is None:
            continue
        recorded += 1
        measured_values.append(milliseconds)
    measured_values.sort()

    return OverviewResponse(
        bank_id=bank_id,
        window_minutes=window_minutes,
        window_seconds=window_seconds,
        total=len(rows),
        allow=counts["allow"],
        warn=counts["warn"],
        hold=counts["hold"],
        unscored=counts["unscored"],
        recorded=recorded,
        not_recorded=len(rows) - recorded,
        p50_measured_stage_ms=nearest_rank(measured_values, 0.50),
        p95_measured_stage_ms=nearest_rank(measured_values, 0.95),
    )


async def get_decision_counts(
    connection: asyncpg.Connection,
    bank_id: str,
    window_minutes: int,
    slice_seconds: int,
) -> DecisionCountsResponse:
    """
    WHAT: Counts a bank's decisions by answer in each slice of a window, for the Live page's time strip.

    WHY: The strip needs one bar per slice, and the decision list only returns single rows. The window ends at the
    bank's newest stored event time (world time), never the wall clock, for the same reason as get_overview().

    Every count comes from bank_decision_requests and is made in SQL. A slice holds the payments after its start up
    to and including the next slice's start, so the newest payment is in the last slice. When the window is not a
    whole number of slices, the oldest slice is the shorter one.

    Args:
        connection: A bank-scoped connection (RLS active for bank_id).
        bank_id: The bank whose decisions are counted.
        window_minutes: The length of the window.
        slice_seconds: The length of one slice.

    Returns:
        ceil(window / slice) slices, oldest first. A bank with no decisions gets all zeros and null starts.
    """
    window_seconds = window_minutes * 60
    slice_count = math.ceil(window_seconds / slice_seconds)
    rows = await connection.fetch(
        """
        WITH bounds AS (
            SELECT max((request->>'event_time')::timestamptz) AS newest
            FROM bank_decision_requests
            WHERE bank_id = $1
        )
        SELECT
            bounds.newest,
            floor(extract(epoch FROM bounds.newest - (d.request->>'event_time')::timestamptz) / $3::int)::int
                AS slices_back,
            d.decision,
            count(*) AS decisions
        FROM bank_decision_requests d
        CROSS JOIN bounds
        WHERE d.bank_id = $1
          AND (d.request->>'event_time')::timestamptz > bounds.newest - ($2::int * interval '1 second')
        GROUP BY bounds.newest, slices_back, d.decision
        """,
        bank_id,
        window_seconds,
        slice_seconds,
    )

    newest: datetime | None = None
    counts = [{"allow": 0, "warn": 0, "hold": 0, "unscored": 0} for _ in range(slice_count)]
    for row in rows:
        newest = row["newest"]
        counts[slice_count - 1 - row["slices_back"]][row["decision"]] = row["decisions"]

    slices: list[DecisionCountSlice] = []
    for index, slice_counts in enumerate(counts):
        start: str | None = None
        if newest is not None:
            seconds_back = min(window_seconds, (slice_count - index) * slice_seconds)
            start = to_ist_iso(newest - timedelta(seconds=seconds_back))
        slices.append(DecisionCountSlice(start=start, **slice_counts))

    return DecisionCountsResponse(
        bank_id=bank_id,
        window_minutes=window_minutes,
        slice_seconds=slice_seconds,
        slices=slices,
    )


def account_point_from_row(row: asyncpg.Record) -> AccountPoint:
    """
    WHAT: Builds one chart point from a decision row of an account.

    Args:
        row: A row with payment_id, event_time, decision, decision_path, score_calibrated and reason_codes.

    Returns:
        The point, with its time in IST.
    """
    return AccountPoint(
        payment_id=row["payment_id"],
        event_time=to_ist_iso(row["event_time"]),
        decision=row["decision"],
        decision_path=row["decision_path"],
        score_calibrated=row["score_calibrated"],
        reason_codes=jsonb_list(row["reason_codes"]),
    )


def bounded_oldest_first(rows: list[asyncpg.Record]) -> tuple[list[asyncpg.Record], bool]:
    """
    WHAT: Keeps the newest MAX_ACCOUNT_POINTS rows and returns them oldest first.

    WHY: The query reads newest first with one extra row, because "the latest 2000 points" is a question about the
    newest rows. The extra row only says whether something older was left out; it is never returned.

    Args:
        rows: Rows read newest first, up to MAX_ACCOUNT_POINTS + 1 of them.

    Returns:
        The kept rows oldest first, and whether older rows were left out.
    """
    truncated = len(rows) > MAX_ACCOUNT_POINTS
    kept = list(rows[:MAX_ACCOUNT_POINTS])
    kept.reverse()
    return kept, truncated


async def get_account_page(
    connection: asyncpg.Connection,
    bank_id: str,
    account_id: str,
    account_risk: AccountRiskHistory,
) -> AccountResponse:
    """
    WHAT: Reads the page of one account.

    WHY: Two risks are shown, and they stay apart. `account_risk` is the risk of the account itself; it was read
    before (console_account_risk.py) and is only passed on. Everything else is about payments, the two things the
    bank knows of each: the decisions it made for payments SENT from the account, and the decisions behind payments
    it RECEIVED. RECEIVED is built from this bank's own credit transactions joined to this bank's decisions, so a
    payment decided by another bank simply does not appear here; that absence is by design, not a gap.

    Args:
        connection: A bank-scoped connection (RLS active for bank_id).
        bank_id: The bank that is asking.
        account_id: The account the page is for.
        account_risk: The stored scores of the account itself.

    Returns:
        The sent and received series (latest 2000 points each, oldest first, with a truncated flag), the labels
        this bank holds, and the latest 20 decisions involving the account.

    Raises:
        ApiError: 404 "account_not_found" when this bank has no transaction and no decision for the account.
    """
    account_known = await connection.fetchval(
        """
        SELECT EXISTS (
            SELECT 1 FROM transactions WHERE bank_id = $1 AND account_id = $2
        ) OR EXISTS (
            SELECT 1 FROM bank_decision_requests
            WHERE bank_id = $1 AND request->>'sender_account_id' = $2
        )
        """,
        bank_id,
        account_id,
    )
    if not account_known:
        raise ApiError(404, "account_not_found", "Account not found")

    sent_rows = await connection.fetch(
        """
        SELECT d.payment_id,
               (d.request->>'event_time')::timestamptz AS event_time,
               d.decision,
               d.decision_path,
               d.score_calibrated,
               d.reason_codes
        FROM bank_decision_requests d
        WHERE d.bank_id = $1
          AND d.request->>'sender_account_id' = $2
        ORDER BY (d.request->>'event_time')::timestamptz DESC, d.payment_id DESC
        LIMIT $3
        """,
        bank_id,
        account_id,
        MAX_ACCOUNT_POINTS + 1,
    )
    sent_kept, sent_truncated = bounded_oldest_first(sent_rows)

    # Only this bank's own credit transactions can join to its own decisions (RLS), so a payment decided by
    # another bank is absent from this series by design.
    received_rows = await connection.fetch(
        """
        SELECT t.payment_id,
               t.event_time,
               d.decision,
               d.decision_path,
               d.score_calibrated,
               d.reason_codes
        FROM transactions t
        JOIN bank_decision_requests d
          ON d.bank_id = t.bank_id
         AND d.payment_id = t.payment_id
        WHERE t.bank_id = $1
          AND t.side = 'credit'
          AND t.account_id = $2
        ORDER BY t.event_time DESC, t.payment_id DESC
        LIMIT $3
        """,
        bank_id,
        account_id,
        MAX_ACCOUNT_POINTS + 1,
    )
    received_kept, received_truncated = bounded_oldest_first(received_rows)

    # The labels table stores only arrival_time (when the bank learned about the label) and recorded_at (the
    # database's own wall clock, which is not domain time). There is no event/occurred time column, so none is
    # reported.
    label_rows = await connection.fetch(
        """
        SELECT source, label_id, verdict, claimed_type, payment_ids, arrival_time
        FROM labels
        WHERE bank_id = $1
          AND account_id = $2
        ORDER BY arrival_time DESC, label_id DESC
        LIMIT $3
        """,
        bank_id,
        account_id,
        MAX_LABELS,
    )

    recent_rows = await connection.fetch(
        """
        SELECT payment_id, event_time, amount_paise, sender_account_id, receiver_vpa,
               decision, decision_path, score_raw, score_calibrated, mode, fallback_reason, reason_codes,
               stage_times_ms
        FROM (
            SELECT d.payment_id,
                   (d.request->>'event_time')::timestamptz AS event_time,
                   (d.request->>'amount_paise')::bigint AS amount_paise,
                   d.request->>'sender_account_id' AS sender_account_id,
                   d.request->>'receiver_vpa' AS receiver_vpa,
                   d.decision,
                   d.decision_path,
                   d.score_raw,
                   d.score_calibrated,
                   d.mode,
                   d.fallback_reason,
                   d.reason_codes,
                   stage.stage_times_ms
            FROM bank_decision_requests d
            LEFT JOIN LATERAL (
                SELECT feature.stage_times_ms
                FROM feature_log feature
                WHERE feature.bank_id = d.bank_id
                  AND feature.payment_id = d.payment_id
                ORDER BY feature.decision_time DESC
                LIMIT 1
            ) stage ON TRUE
            WHERE d.bank_id = $1
              AND d.request->>'sender_account_id' = $2

            UNION ALL

            SELECT d.payment_id,
                   t.event_time AS event_time,
                   (d.request->>'amount_paise')::bigint AS amount_paise,
                   d.request->>'sender_account_id' AS sender_account_id,
                   d.request->>'receiver_vpa' AS receiver_vpa,
                   d.decision,
                   d.decision_path,
                   d.score_raw,
                   d.score_calibrated,
                   d.mode,
                   d.fallback_reason,
                   d.reason_codes,
                   stage.stage_times_ms
            FROM transactions t
            JOIN bank_decision_requests d
              ON d.bank_id = t.bank_id
             AND d.payment_id = t.payment_id
            LEFT JOIN LATERAL (
                SELECT feature.stage_times_ms
                FROM feature_log feature
                WHERE feature.bank_id = d.bank_id
                  AND feature.payment_id = d.payment_id
                ORDER BY feature.decision_time DESC
                LIMIT 1
            ) stage ON TRUE
            WHERE t.bank_id = $1
              AND t.side = 'credit'
              AND t.account_id = $2
        ) account_payments
        ORDER BY event_time DESC, payment_id DESC
        LIMIT $3
        """,
        bank_id,
        account_id,
        RECENT_PAYMENT_LIMIT,
    )

    return AccountResponse(
        bank_id=bank_id,
        account_id=account_id,
        sent=[account_point_from_row(row) for row in sent_kept],
        received=[account_point_from_row(row) for row in received_kept],
        sent_truncated=sent_truncated,
        received_truncated=received_truncated,
        labels=[
            AccountLabel(
                source=row["source"],
                label_id=row["label_id"],
                verdict=row["verdict"],
                claimed_type=row["claimed_type"],
                payment_ids=[str(payment_id) for payment_id in row["payment_ids"]],
                arrival_time=to_ist_iso(row["arrival_time"]),
            )
            for row in label_rows
        ],
        recent_payments=[decision_summary_from_row(row) for row in recent_rows],
        account_risk=account_risk,
    )


def read_report_file(directory: Path, file_name: str, label: str) -> dict[str, Any]:
    """
    WHAT: Reads one saved Level 18 JSON file and returns it as stored.

    WHY: The model page shows the saved evidence itself, so a number on the page can always be traced back to the
    file it came from. Nothing is recalculated, rounded or reordered here. A missing file is reported with the
    name of the file that is missing, so a broken build is obvious instead of showing an empty page.

    Args:
        directory: The folder that holds the file.
        file_name: The file's name inside that folder.
        label: The page key the file belongs to, used in the error message.

    Returns:
        The parsed JSON content, exactly as stored.

    Raises:
        ApiError: 503 "console_report_missing" naming the file when it does not exist.
    """
    path = directory / file_name
    if not path.is_file():
        raise ApiError(
            503,
            "console_report_missing",
            f"The console's {label} file is missing: {file_name}",
        )
    return orjson.loads(path.read_bytes())


def get_model_page() -> ModelResponse:
    """
    WHAT: Builds the model page from the Level 18 saved files and the live scoring switch.

    WHY: The console must show the same artefacts the model work produced, and the same per-bank switch the
    decision path is using. The switch is read from api.v1.decision_scoring.DECISION_SCORING_MODES (imported above),
    which is the module the decision path uses; reading the YAML again here could disagree with it.

    Returns:
        The four console files, the two model cards, and the per-bank scoring modes, unchanged.

    Raises:
        ApiError: 503 "console_report_missing" naming the first file that is missing.
    """
    response = {
        name: read_report_file(CONSOLE_REPORT_DIR, file_name, name) for name, file_name in CONSOLE_REPORT_FILES.items()
    }
    model_cards = ModelCards(
        payment=read_report_file(MODEL_CARD_DIR, MODEL_CARD_FILES["payment"], "payment model card"),
        account=read_report_file(MODEL_CARD_DIR, MODEL_CARD_FILES["account"], "account model card"),
    )
    return ModelResponse(
        comparison=response["comparison"],
        calibration=response["calibration"],
        hidden_depth=response["hidden_depth"],
        reason_codes=response["reason_codes"],
        model_cards=model_cards,
        scoring_modes=dict(DECISION_SCORING_MODES),
        thresholds=ModelThresholds(
            hold=DECISION_THRESHOLDS.hold,
            warn=DECISION_THRESHOLDS.warn,
            applies_to="raw_score",
            source="config/decision_thresholds.yaml:hold.value, warn.value",
        ),
        operating_points=operating_points(response["comparison"]),
        score_readers=score_readers(),
        explanations=_explanation_status(),
    )


# --- Actions, approvals and appeals (Level 21u) ---------------------------------------------------------------
# The action-chooser tables from migration 0023 hold what the chooser decided and what the bank did about it. The
# console only reads these rows back: no value is recomputed, and every amount stays in paise.

#: The columns every action summary needs, joined onto the actions row "a" and its decision "d".
ACTION_SUMMARY_COLUMNS = """
    a.id AS action_id,
    a.decision_id,
    a.run_id,
    a.account_id,
    d.account_type,
    a.action,
    a.complaint_id,
    a.amount_paise,
    d.expected_harm_paise,
    a.status,
    d.decided_at,
    a.expires_at,
    a.released_at,
    EXISTS (
        SELECT 1
        FROM appeals appeal
        WHERE appeal.action_id = a.id
          AND appeal.bank_id = a.bank_id
          AND appeal.status = 'open'
    ) AS has_open_appeal
"""

#: The table join every action summary query uses. The decision is joined on the bank too, so a row can never
#: pair with another bank's decision even before row-level security applies.
ACTION_SUMMARY_FROM = """
    FROM actions a
    JOIN decisions d
      ON d.id = a.decision_id
     AND d.bank_id = a.bank_id
"""


def candidates_from_jsonb(raw: Any) -> list[Candidate]:
    """
    WHAT: Reads the stored decisions.candidates JSONB array into Candidate models.

    WHY: The detail and approval pages show the candidate snapshot exactly as the chooser saved it. The column is
    NOT NULL JSONB, so a missing value or something that is not an array of candidate objects is a broken row
    and raises ValueError instead of showing an empty list.

    Args:
        raw: The column value: JSON text, a list, or None (which is refused).

    Returns:
        One Candidate per stored entry, in stored order.

    Raises:
        ValueError: If the value is None or not a JSON array, or an entry is not a candidate object.
    """
    if raw is None:
        raise ValueError("decisions.candidates must not be NULL")
    if isinstance(raw, (str, bytes)):
        loaded = orjson.loads(raw)
    else:
        loaded = raw
    if not isinstance(loaded, list):
        raise ValueError(f"decisions.candidates must be a JSON array, got {type(loaded).__name__}")
    candidates: list[Candidate] = []
    for item in loaded:
        if not isinstance(item, dict):
            raise ValueError(f"each decision candidate must be a JSON object, got {type(item).__name__}")
        candidates.append(Candidate.model_validate(item))
    return candidates


#: Sent instead of the formulas when today's costs file is not the one the decision was priced with.
COSTS_CHANGED_NOTE = "costs changed since this decision"


@functools.lru_cache(maxsize=2)
def costs_with_hash(sha256: str) -> DecisionCosts:
    """The costs file whose content has this hash. A page can show a hundred decisions made with the same file."""
    del sha256
    return load_decision_costs(DEFAULT_COSTS_PATH)


def candidates_with_formulas(candidates: list[Candidate], row: asyncpg.Record) -> tuple[list[Candidate], str | None]:
    """
    WHAT: Adds to each stored candidate the inputs it was priced from.

    WHY: A screen can then show how a harm arose without working it out itself. Today's prices must never be
    shown beside an older decision, so the costs file has to have the sha256 stored on the decision. The harms
    themselves stay the stored ones.

    Args:
        candidates: The stored candidates.
        row: The decision's mule_probability, case_kind, account_type, balance_paise, payment_amount_paise and
            costs_sha256.

    Returns:
        The candidates and None, or the candidates without formulas and the reason why.

    Raises:
        ValueError: If a stored candidate names an action the matching costs file does not price.
        OSError: If the costs file cannot be read.
    """
    current = costs_file_sha256(DEFAULT_COSTS_PATH)
    if current != row["costs_sha256"]:
        return candidates, COSTS_CHANGED_NOTE
    costs = costs_with_hash(current)
    at_risk_paise = money_at_risk(row["case_kind"], row["payment_amount_paise"], row["balance_paise"])
    priced: list[Candidate] = []
    for candidate in candidates:
        policy = costs.actions.get(candidate.action)
        if policy is None:
            raise ValueError(f"stored candidate {candidate.action!r} is not in the costs file")
        formula = CandidateFormula(
            mule_probability=row["mule_probability"],
            at_risk_paise=at_risk_paise,
            protected_paise=candidate.protected_paise,
            restriction_days=policy.restriction_days,
            restriction_day_cost_paise=costs.restriction_day_cost_paise,
            segment_weight=costs.segment_weights[row["account_type"]],
            share_restricted=restricted_share(policy, candidate.protected_paise, at_risk_paise),
            analyst_cost_paise=costs.analyst_cost_paise if candidate.needs_approval else None,
        )
        priced.append(candidate.model_copy(update={"formula": formula}))
    return priced, None


def complaint_ids_from_column(raw: Any) -> list[str]:
    """
    WHAT: Reads the stored decisions.complaint_ids TEXT array into a list of strings.

    WHY: The column is NOT NULL, so anything but a list is a broken row and must raise instead of being shown
    as no complaints.

    Args:
        raw: The column value handed back by asyncpg.

    Returns:
        The complaint ids as strings, in stored order.

    Raises:
        ValueError: If the value is not a list.
    """
    if not isinstance(raw, list):
        raise ValueError(f"decisions.complaint_ids must be a TEXT array, got {type(raw).__name__}")
    return [str(item) for item in raw]


def action_summary_from_row(row: asyncpg.Record) -> ActionSummary:
    """
    WHAT: Builds one ActionSummary from a row with the columns named in ACTION_SUMMARY_COLUMNS.

    WHY: The list, the detail's sibling list and the approval list all show the same action shape, so the
    translation from stored row to response happens in one place and every time is converted to IST the same way.

    Args:
        row: A row with the ACTION_SUMMARY_COLUMNS keys plus any extra columns the caller selected.

    Returns:
        The action summary, with amounts in paise and times in IST.
    """
    return ActionSummary(
        action_id=row["action_id"],
        decision_id=row["decision_id"],
        run_id=row["run_id"],
        account_id=row["account_id"],
        account_type=row["account_type"],
        action=row["action"],
        complaint_id=row["complaint_id"],
        amount_paise=row["amount_paise"],
        expected_harm_paise=row["expected_harm_paise"],
        status=row["status"],
        decided_at=to_ist_iso(row["decided_at"]),
        expires_at=to_ist_iso(row["expires_at"]),
        released_at=None if row["released_at"] is None else to_ist_iso(row["released_at"]),
        has_open_appeal=bool(row["has_open_appeal"]),
    )


async def count_actions(connection: asyncpg.Connection, bank_id: str) -> ActionTotals:
    """
    WHAT: Counts all of one bank's action rows by status, its open appeals and its actives about to expire.

    WHY: The list is cut at a limit, so counting the returned rows would be wrong for a larger bank. "About to
    expire" is measured from the newest decided_at of the bank, because the data is a simulated world whose
    clock is not the server's.

    Args:
        connection: A bank-scoped connection (RLS active for bank_id).
        bank_id: The bank whose rows are counted.

    Returns:
        The totals. A bank with no rows gets zeros.
    """
    row = await connection.fetchrow(
        """
        WITH newest AS (
            SELECT max(decided_at) AS decided_at FROM decisions WHERE bank_id = $1
        )
        SELECT
            count(*) FILTER (WHERE a.status = 'active') AS active,
            count(*) FILTER (WHERE a.status = 'pending_approval') AS pending_approval,
            count(*) FILTER (WHERE a.status = 'released') AS released,
            count(*) FILTER (WHERE a.status = 'rejected') AS rejected,
            count(*) FILTER (WHERE a.status = 'expired') AS expired,
            count(*) FILTER (
                WHERE a.status = 'active'
                  AND a.expires_at > newest.decided_at
                  AND a.expires_at <= newest.decided_at + interval '24 hours'
            ) AS expiring_24h,
            (SELECT count(*) FROM appeals WHERE bank_id = $1 AND status = 'open') AS open_appeals
        FROM actions a
        CROSS JOIN newest
        WHERE a.bank_id = $1
        """,
        bank_id,
    )
    return ActionTotals.model_validate(dict(row))


async def list_actions(
    connection: asyncpg.Connection,
    bank_id: str,
    status: str | None,
    limit: int,
) -> ActionList:
    """
    WHAT: Reads one bounded page of a bank's action rows, newest decided first.

    WHY: A decision may write several action rows (one per complaint for a lien or hold), and each row is shown
    with the decision's expected harm, so the console reads from the actions table joined to its decision. One
    extra row is fetched only to set truncated, never returned.

    Args:
        connection: A bank-scoped connection (RLS active for bank_id).
        bank_id: The bank whose action rows are read.
        status: Keep only rows with this stored status, or None for every status.
        limit: How many rows to return, 1..200 (the router enforces the range).

    Returns:
        The page of action summaries, whether older rows were left out, and the bank's totals per status.
    """
    rows = await connection.fetch(
        "SELECT "
        + ACTION_SUMMARY_COLUMNS
        + ACTION_SUMMARY_FROM
        + """
        WHERE a.bank_id = $1
          AND ($2::text IS NULL OR a.status = $2)
        ORDER BY d.decided_at DESC, a.id DESC
        LIMIT $3
        """,
        bank_id,
        status,
        limit + 1,
    )
    truncated = len(rows) > limit
    kept = rows[:limit]
    return ActionList(
        items=[action_summary_from_row(row) for row in kept],
        truncated=truncated,
        totals=await count_actions(connection, bank_id),
    )


def next_best_candidate(candidates: list[Candidate], chosen_action: str) -> Candidate | None:
    """
    WHAT: Picks the lowest-harm candidate that was usable and is not the action the chooser took.

    WHY: An analyst looking at an approval task needs to see the alternative the chooser rejected. The stored
    candidate list is already in severity order, so taking the first minimum keeps an exact tie on the milder
    action, the same rule the chooser used.

    Args:
        candidates: The stored candidates, in stored (severity) order.
        chosen_action: The action the chooser chose, which is never its own alternative.

    Returns:
        The usable candidate other than the chosen action with the lowest expected_harm_paise, or None when the
        stored list has no such candidate.
    """
    usable: list[Candidate] = []
    for candidate in candidates:
        if candidate.precondition_met and candidate.action != chosen_action:
            usable.append(candidate)
    if not usable:
        return None
    return min(usable, key=lambda candidate: candidate.expected_harm_paise)


async def get_action_detail(
    connection: asyncpg.Connection,
    bank_id: str,
    action_id: int,
) -> ActionDetail:
    """
    WHAT: Reads one action row with its stored decision snapshot, sibling actions, appeals and approval task.

    WHY: A bank asking for another bank's action must get the same answer as an action that does not exist, so
    every query names bank_id as well as relying on RLS, and a missing row is a 404 action_not_found.

    Args:
        connection: A bank-scoped connection (RLS active for bank_id).
        bank_id: The bank that is asking.
        action_id: The actions row id.

    Returns:
        The action detail, copied from the stored rows, with each candidate's formula inputs or the note why not.

    Raises:
        ApiError: 404 "action_not_found" when this bank has no such action row.
        ValueError: If a stored JSONB or TEXT array column has a shape the response cannot represent.
    """
    row = await connection.fetchrow(
        "SELECT "
        + ACTION_SUMMARY_COLUMNS
        + ", d.case_id, d.case_kind, d.mule_probability, d.balance_paise, d.complaint_ids, d.chosen_action,"
        " d.needs_approval, d.reasons, d.candidates, d.payment_amount_paise, d.costs_sha256"
        + ACTION_SUMMARY_FROM
        + """
        WHERE a.bank_id = $1
          AND a.id = $2
        """,
        bank_id,
        action_id,
    )
    if row is None:
        raise ApiError(404, "action_not_found", "Action not found")
    summary = action_summary_from_row(row)

    sibling_rows = await connection.fetch(
        "SELECT "
        + ACTION_SUMMARY_COLUMNS
        + ACTION_SUMMARY_FROM
        + """
        WHERE a.bank_id = $1
          AND a.decision_id = $2
        ORDER BY a.id
        """,
        bank_id,
        row["decision_id"],
    )
    appeal_rows = await connection.fetch(
        """
        SELECT id, status, reason, opened_at, resolved_at
        FROM appeals
        WHERE bank_id = $1
          AND action_id = $2
        ORDER BY opened_at, id
        """,
        bank_id,
        action_id,
    )
    task_row = await connection.fetchrow(
        """
        SELECT id, status, created_at, resolved_at
        FROM approval_tasks
        WHERE bank_id = $1
          AND action_id = $2
        """,
        bank_id,
        action_id,
    )

    reasons = jsonb_list(row["reasons"])
    if reasons is None:
        raise ValueError("decisions.reasons must not be NULL")

    candidates, formula_note = candidates_with_formulas(candidates_from_jsonb(row["candidates"]), row)

    return ActionDetail(
        **summary.model_dump(),
        decision=ActionDecision(
            case_id=row["case_id"],
            case_kind=row["case_kind"],
            mule_probability=row["mule_probability"],
            balance_paise=row["balance_paise"],
            complaint_ids=complaint_ids_from_column(row["complaint_ids"]),
            chosen_action=row["chosen_action"],
            needs_approval=row["needs_approval"],
            expected_harm_paise=row["expected_harm_paise"],
            reasons=reasons,
            candidates=candidates,
            formula_note=formula_note,
        ),
        sibling_actions=[action_summary_from_row(sibling) for sibling in sibling_rows],
        appeals=[
            Appeal(
                appeal_id=appeal["id"],
                status=appeal["status"],
                reason=appeal["reason"],
                opened_at=to_ist_iso(appeal["opened_at"]),
                resolved_at=None if appeal["resolved_at"] is None else to_ist_iso(appeal["resolved_at"]),
            )
            for appeal in appeal_rows
        ],
        approval_task=(
            None
            if task_row is None
            else ApprovalTask(
                task_id=task_row["id"],
                status=task_row["status"],
                created_at=to_ist_iso(task_row["created_at"]),
                resolved_at=None if task_row["resolved_at"] is None else to_ist_iso(task_row["resolved_at"]),
            )
        ),
    )


async def list_approvals(connection: asyncpg.Connection, bank_id: str) -> ApprovalList:
    """
    WHAT: Reads every open approval task of one bank, oldest first, with the case facts and the next-best action.

    WHY: An analyst works the oldest open task first. The next-best action is read from the stored candidates
    JSONB; it is never recomputed, so the page shows the same comparison the chooser saved.

    Args:
        connection: A bank-scoped connection (RLS active for bank_id).
        bank_id: The bank whose open tasks are read.

    Returns:
        The open tasks with their action summary, mule probability, complaint count and next-best candidate.
    """
    rows = await connection.fetch(
        "SELECT t.id AS task_id, t.created_at AS task_created_at,"
        + ACTION_SUMMARY_COLUMNS
        + ", d.mule_probability, d.complaint_ids, d.chosen_action, d.candidates"
        + """
        FROM approval_tasks t
        JOIN actions a
          ON a.id = t.action_id
         AND a.bank_id = t.bank_id
        JOIN decisions d
          ON d.id = a.decision_id
         AND d.bank_id = a.bank_id
        WHERE t.bank_id = $1
          AND t.status = 'open'
        ORDER BY t.created_at ASC, t.id ASC
        """,
        bank_id,
    )
    items: list[ApprovalItem] = []
    for row in rows:
        candidates = candidates_from_jsonb(row["candidates"])
        next_best = next_best_candidate(candidates, row["chosen_action"])
        items.append(
            ApprovalItem(
                task_id=row["task_id"],
                created_at=to_ist_iso(row["task_created_at"]),
                action=action_summary_from_row(row),
                mule_probability=row["mule_probability"],
                complaint_count=len(complaint_ids_from_column(row["complaint_ids"])),
                next_best_action=None if next_best is None else next_best.action,
                next_best_expected_harm_paise=None if next_best is None else next_best.expected_harm_paise,
            )
        )
    return ApprovalList(items=items, can_decide=config.console_writes_enabled)
