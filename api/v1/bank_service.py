# File: api/v1/bank_service.py
# Purpose: Decoupled business logic and in-process bank client execution for Level 14c.
#
# Enables invoking bank API domain operations directly without HTTP transport or signing overhead,
# while preserving exact database transaction semantics, schema validation, and idempotency guarantees.

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Literal, TypeVar

import asyncpg
import orjson
from pydantic import BaseModel, ValidationError

from api.v1.bank_scope import bank_scoped_transaction
from api.v1.decision_scoring import DECISION_SCORING_MODES, decide_for_transaction
from api.v1.errors import ApiError
from api.v1.idempotency import (
    IdempotencyStateError,
    Outcome,
    claim_idempotency_key,
    hash_request,
    store_idempotent_response,
)
from api.v1.models import (
    POLICY,
    AccountEventRequest,
    AccountEventResponse,
    BankMode,
    ComplaintRequest,
    ComplaintResponse,
    DecisionRequest,
    DecisionResponse,
    TransactionResponse,
    TransactionSideRequest,
    WithdrawalRequest,
    WithdrawalResponse,
)
from api.v1.upi_outbox import UpiPaymentSide, record_upi_side, validate_side
from core.config import config
from core.decision_spans import (
    ACTION,
    FEATURE_COMPUTE,
    FEATURE_LOG_WRITE,
    REGISTRY_WAIT,
    decision_trace,
    mark_duplicate,
    stage,
    stored_stage_times,
)
from core.event_clock import Clock, WallClock
from decisions.payment_calibration import PaymentCalibrator
from decisions.payment_scorer import DecisionPath, PaymentScorer, Verdict
from decisions.trace_ledger import Disputed
from decisions.trace_store import start_trace
from features.account_keys import AccountFeaturesSettings, extract_run_id
from features.decision_features import compute_decision_row
from features.feature_log import (
    FeatureLogRow,
    canonical_feature_names,
    insert_feature_log_row,
)
from features.registry_prefetch import (
    PrefetchedScreener,
    RegistryGateway,
    prefetch_registry_answers,
    prepare_registry_questions,
)
from features.registry_screening import RegistryScreener

logger = logging.getLogger(__name__)

ModelT = TypeVar("ModelT", bound=BaseModel)

DECISION_UNIQUE_CONSTRAINT: str = "uq_bank_decision_requests_bank_payment"
COMPLAINT_UNIQUE_CONSTRAINT: str = "uq_bank_complaints_bank_complaint"
DECISION_REASON: str = "scoring is not enabled until Level 19"
# The two answers a scored bank receives say which path answered; the stored row carries the same fields
# (decision_path, fallback_reason, reason_codes), so a client can tell them apart without parsing this text.
MODEL_DECISION_REASON: str = "the frozen payment model answered this decision"
RULES_DECISION_REASON: str = "the A-074 rules answered this decision"


def get_bank_mode(bank_id: str) -> BankMode:
    """Returns the configured operating mode (shadow or live) for the specified bank identifier."""
    if bank_id not in POLICY.bank_modes:
        raise ValueError(f"No bank mode configured for bank {bank_id!r}")
    return POLICY.bank_modes[bank_id]


@dataclass(frozen=True)
class IdempotentOutcome:
    """
    WHAT: Represents the final result of an idempotently executed or replayed bank operation.
    It encapsulates the numeric HTTP-equivalent status code, the response body dictionary,
    and a boolean indicating whether the response was replayed from a previously cached execution.

    WHY: Decouples idempotency result representation from FastAPI ORJSONResponse objects,
    allowing service-layer callers and in-process clients to consume the response natively.
    """

    status: int
    body: dict[str, Any]
    replayed: bool


async def run_idempotent_operation(
    pool: asyncpg.Pool,
    bank_id: str,
    idempotency_key: str,
    request_hash: str,
    now: datetime,
    handler: Callable[[asyncpg.Connection], Awaitable[tuple[int, dict[str, Any]]]],
) -> IdempotentOutcome:
    """
    WHAT: Coordinates atomic execution of an idempotent write operation within a bank-scoped transaction.
    It acquires a database connection, begins a bank-scoped transaction, and attempts to claim the
    provided idempotency key. If a conflict is detected, it raises an ApiError(409); if the key was
    previously completed, it replays the stored status and body; otherwise, it executes the business handler,
    caches the returned status and body, and commits atomically.

    WHY: Establishes a shared, transport-independent idempotency boundary for both HTTP endpoint requests
    and InProcessBankClient calls, guaranteeing identical deduplication and conflict behavior across all callers.

    Args:
        pool: Connection pool for acquiring tenant database connections.
        bank_id: Commercial bank identifier scoping the transaction.
        idempotency_key: Client-supplied idempotency key string.
        request_hash: SHA-256 digest of the request method, path, and body bytes.
        now: Current timezone-aware transport timestamp.
        handler: Async callable executing the business write on the scoped connection.

    Returns:
        An IdempotentOutcome containing status code, response body dictionary, and replay boolean.

    Raises:
        ApiError: 409 'idempotency_key_reused' if the key was previously claimed with a different request hash.
        IdempotencyStateError: If a replayed record lacks stored response status or body.
    """
    async with pool.acquire() as connection:
        async with bank_scoped_transaction(connection, bank_id) as scoped:
            claim = await claim_idempotency_key(scoped, bank_id, idempotency_key, request_hash, now)
            if claim.outcome == Outcome.CONFLICT:
                raise ApiError(409, "idempotency_key_reused", "This Idempotency-Key was used with a different request")
            if claim.outcome == Outcome.REPLAY:
                if claim.stored_status is None or claim.stored_body is None:
                    raise IdempotencyStateError("A replayed idempotency key has no stored response")
                return IdempotentOutcome(
                    status=claim.stored_status,
                    body=claim.stored_body,
                    replayed=True,
                )
            status, body = await handler(scoped)
            await store_idempotent_response(scoped, bank_id, idempotency_key, status, body)
            return IdempotentOutcome(status=status, body=body, replayed=False)


async def compute_decision_features(
    bank_id: str,
    request: DecisionRequest,
    *,
    redis_client: Any = None,
    decision_clock: Any = None,
    settings: AccountFeaturesSettings | None = None,
    screener: RegistryScreener | None = None,
    dpip_key: str | None = None,
    registry: RegistryGateway | None = None,
    run_scoped_watermarks: bool = False,
    feature_logging_enabled: bool | None = None,
) -> FeatureLogRow | None:
    """
    WHAT: Builds the feature_log row for one decision request, or returns None when feature logging is off.

    WHY: A-076 (e) puts the feature step before the decision transaction. Every read this step needs (Redis and the
    registry) is independent of the bank-scoped transaction, so both transports build the row out here and hand it
    to record_decision. A duplicate payment then costs a discarded feature row, never a second stored row.

    Args:
        bank_id: Commercial bank identifier.
        request: Validated DecisionRequest model.
        redis_client: Optional Redis client for watermark and account feature lookups.
        decision_clock: Optional clock instance for evaluation timestamp.
        settings: Optional AccountFeaturesSettings.
        screener: Optional RegistryScreener instance.
        dpip_key: Optional explicit DPIP HMAC key for registry screening.
        registry: Optional RegistryGateway. With it and a DPIP key, the registry questions are asked on this
            event loop through the shared connection pool before the features are computed in a worker thread.
        run_scoped_watermarks: Whether to read run-scoped watermarks.
        feature_logging_enabled: Optional override for config.decision_feature_logging_enabled.

    Returns:
        The FeatureLogRow to insert, or None when feature logging is disabled.
    """
    should_log_features = (
        feature_logging_enabled
        if feature_logging_enabled is not None
        else config.decision_feature_logging_enabled
    )
    if not should_log_features:
        return None

    clk = decision_clock if decision_clock is not None else WallClock()
    try:
        arrival_cutoff = None
        row_screener = screener
        if registry is not None and dpip_key and redis_client is not None:
            # (a) the blocking Redis work in a worker thread, (b) the registry questions on this event
            # loop through the shared pool, (c) the features in a worker thread, from the answers.
            prepared = await asyncio.to_thread(
                prepare_registry_questions,
                redis_client,
                bank_id,
                request,
                dpip_key,
                settings,
                run_scoped_watermarks=run_scoped_watermarks,
            )
            if prepared is not None:
                arrival_cutoff, questions = prepared
                with stage(REGISTRY_WAIT):
                    answers = await prefetch_registry_answers(
                        registry.client_for(bank_id, extract_run_id(request.payment_id)),
                        questions,
                        registry.registry_timeout_seconds,
                    )
                row_screener = PrefetchedScreener(answers)
        return await asyncio.to_thread(
            compute_decision_row,
            redis_client=redis_client,
            bank_id=bank_id,
            request=request,
            clock=clk,
            settings=settings,
            screener=row_screener,
            dpip_key=dpip_key,
            arrival_cutoff=arrival_cutoff,
            run_scoped_watermarks=run_scoped_watermarks,
        )
    except Exception as exc:
        logger.warning(
            "Failed to compute decision features for payment %s on bank %s: %s",
            request.payment_id,
            bank_id,
            exc,
        )
        return FeatureLogRow(
            bank_id=bank_id,
            payment_id=request.payment_id,
            run_id=extract_run_id(request.payment_id),
            account_id=request.sender_account_id,
            decision_time=request.event_time,
            decided_at=clk.now_ist(),
            arrival_cutoff=None,
            watermark_lag_ms=None,
            status="error",
            feature_values={name: None for name in canonical_feature_names()},
            missing_request_fields=[],
            registry_answers=[],
            error_type=type(exc).__name__,
            error_message=str(exc),
        )


def _stored_scoring_fields(
    bank_id: str,
    verdict: Verdict,
    calibrator: PaymentCalibrator | None,
) -> tuple[DecisionPath | None, float | None, float | None, str | None, list[str] | None]:
    """
    WHAT: Turns a verdict into the five scoring values stored with a decision and sent back in its response.

    WHY: An unscored decision stores and returns nothing new, so rows written today stay byte-identical; a scored
    one records which path answered, its raw score, its calibrated score and its reasons. Calibrating here keeps a
    single place where the stored calibrated score is computed from the stored raw score.

    Args:
        bank_id: The sending bank, used only in error messages.
        verdict: The answer decide_for_transaction reached before the transaction.
        calibrator: The shipped calibrator; needed only when the model answered.

    Returns:
        (decision_path, score_raw, score_calibrated, fallback_reason, reason_codes), where every value is None for
        an unscored answer and score_calibrated is None unless the model answered.

    Raises:
        ValueError: If the model answered without a raw score or without a loaded calibrator.
    """
    if verdict.action == "unscored":
        return None, None, None, None, None
    if verdict.path != "model":
        return verdict.path, None, None, verdict.fallback_reason, verdict.reason_codes
    if verdict.raw_score is None:
        raise ValueError(f"bank {bank_id!r} answered from the model without a raw score")
    if calibrator is None:
        raise ValueError(f"bank {bank_id!r} answered from the model but no calibrator was loaded")
    return (
        verdict.path,
        verdict.raw_score,
        calibrator.calibrate(verdict.raw_score),
        verdict.fallback_reason,
        verdict.reason_codes,
    )


def _decision_reason(verdict: Verdict) -> str:
    """
    WHAT: Picks the one-line reason text a decision response carries.

    WHY: The response always has a reason string, and clients already show it; it must say plainly which path
    answered, while an unscored bank keeps the exact sentence it saw before scoring existed.

    Args:
        verdict: The answer decide_for_transaction reached.

    Returns:
        The reason sentence for this answer's path.
    """
    if verdict.action == "unscored":
        return DECISION_REASON
    if verdict.path == "model":
        return MODEL_DECISION_REASON
    return RULES_DECISION_REASON


async def record_decision(
    connection: asyncpg.Connection,
    bank_id: str,
    request: DecisionRequest,
    *,
    redis_client: Any = None,
    decision_clock: Any = None,
    settings: AccountFeaturesSettings | None = None,
    screener: RegistryScreener | None = None,
    feature_row: FeatureLogRow | None = None,
    dpip_key: str | None = None,
    registry: RegistryGateway | None = None,
    run_scoped_watermarks: bool = False,
    feature_logging_enabled: bool | None = None,
    verdict: Verdict | None = None,
    calibrator: PaymentCalibrator | None = None,
) -> tuple[int, dict[str, Any]]:
    """
    WHAT: Executes the business logic for recording a bank payment decision evaluation request.
    It inserts a record into bank_decision_requests with the bank's configured operating mode and the answer the
    bank was given, and returns that same answer. When decision_feature_logging_enabled is configured, also
    records point-in-time canonical features in feature_log atomically.

    WHY: Moves the decision write logic from the HTTP router into a reusable service function
    callable both by the HTTP route and in-process simulation connectors.

    Args:
        connection: Active bank-scoped database connection.
        bank_id: Commercial bank identifier.
        request: Validated DecisionRequest model.
        redis_client: Optional Redis client for watermark and account feature lookups.
        decision_clock: Optional clock instance for evaluation timestamp.
        settings: Optional AccountFeaturesSettings.
        screener: Optional RegistryScreener instance.
        feature_row: FeatureLogRow built by compute_decision_features before the transaction (A-076 (e)); when it is
            None, the row is built here first, which is what direct callers outside the two transports still do.
        dpip_key: Optional explicit DPIP HMAC key for registry screening.
        registry: Optional RegistryGateway. With it and a DPIP key, the registry questions are asked on this
            event loop through the shared connection pool before the features are computed in a worker thread.
        verdict: The answer decide_for_transaction reached before the transaction. None means no verdict was
            decided, which stores and returns today's unscored answer (direct callers such as the showcase).
        calibrator: The shipped payment calibrator, used to store the calibrated score of a model answer.
            A model answer without it is refused, because an uncalibrated score must never be stored as calibrated.

    Returns:
        Tuple of status code (200) and response body dictionary.

    Raises:
        ApiError: 409 'payment_already_decided' if a decision was already requested for this payment_id.
        ValueError: If a model verdict arrives without its raw score or without a calibrator.
    """
    if verdict is None:
        verdict = Verdict(action="unscored", path="unscored", raw_score=None, fallback_reason=None, reason_codes=[])
    decision_path, score_raw, score_calibrated, fallback_reason, reason_codes = _stored_scoring_fields(
        bank_id, verdict, calibrator
    )
    request_json = orjson.dumps(request.model_dump(mode="json")).decode("utf-8")
    mode = get_bank_mode(bank_id)
    try:
        await connection.execute(
            """
            INSERT INTO bank_decision_requests (
                bank_id, payment_id, request, decision, mode,
                decision_path, score_raw, score_calibrated, fallback_reason, reason_codes
            )
            VALUES ($1, $2, $3::jsonb, $4, $5, $6, $7, $8, $9, $10::jsonb)
            """,
            bank_id,
            request.payment_id,
            request_json,
            verdict.action,
            mode,
            decision_path,
            score_raw,
            score_calibrated,
            fallback_reason,
            None if reason_codes is None else orjson.dumps(reason_codes).decode("utf-8"),
        )
    except asyncpg.UniqueViolationError as error:
        if error.constraint_name != DECISION_UNIQUE_CONSTRAINT:
            raise
        # A-076 (e): the winner of the unique constraint owns the stored decision, so this verdict is dropped
        # rather than logged. The caller still receives the 409 it always received.
        mark_duplicate()
        raise ApiError(409, "payment_already_decided", "A decision was already requested for this payment") from error

    row = feature_row
    if row is None:
        # Direct callers (showcase, benchmarks, tests) may not have built the row yet; the transports build it
        # before the transaction through compute_decision_features (A-076 (e)).
        row = await compute_decision_features(
            bank_id,
            request,
            redis_client=redis_client,
            decision_clock=decision_clock,
            settings=settings,
            screener=screener,
            dpip_key=dpip_key,
            registry=registry,
            run_scoped_watermarks=run_scoped_watermarks,
            feature_logging_enabled=feature_logging_enabled,
        )
    if row is not None:
        # The times go in with the same INSERT, so only stages that have already finished can be stored.
        row = replace(row, stage_times_ms=stored_stage_times())
        with stage(FEATURE_LOG_WRITE):
            await insert_feature_log_row(connection, row)

    response = DecisionResponse(
        payment_id=request.payment_id,
        decision=verdict.action,
        mode=mode,
        reason=_decision_reason(verdict),
        decision_path=decision_path,
        score_raw=score_raw,
        score_calibrated=score_calibrated,
        fallback_reason=fallback_reason,
        reason_codes=reason_codes,
    )
    # exclude_none is the decision endpoint's own serialization rule (A-076 (f)): a bank on "unscored" must see the
    # same four keys it saw before the scoring fields existed, and the idempotency cache stores this same body.
    return 200, response.model_dump(mode="json", exclude_none=True)


async def record_transaction(
    connection: asyncpg.Connection,
    bank_id: str,
    request: TransactionSideRequest,
    ingestion_clock: Clock | None = None,
) -> tuple[int, dict[str, Any]]:
    """
    WHAT: Validates and persists one side (debit or credit) of a UPI payment into transactions and outbox.
    It constructs the internal UpiPaymentSide, validates side-level rules, and calls record_upi_side.

    WHY: Provides the core business transaction ingestion logic independently of HTTP request envelopes.

    Args:
        connection: Active bank-scoped database connection.
        bank_id: Commercial bank identifier.
        request: Validated TransactionSideRequest model.
        ingestion_clock: Optional domain ingestion clock for stamping arrival_time.

    Returns:
        Tuple of status code (201) and response body dictionary.

    Raises:
        ApiError: 422 'invalid_body' if the transaction side violates consistency rules.
    """
    upi_side = UpiPaymentSide(
        payment_id=request.payment_id,
        bank_id=bank_id,
        side=request.side,
        account_id=request.account_id,
        counterparty_bank_id=request.counterparty_bank_id,
        sender_bank_id=request.sender_bank_id,
        receiver_bank_id=request.receiver_bank_id,
        amount_paise=request.amount_paise,
        event_time=request.event_time,
        status=request.status,
        counterparty_vpa=request.counterparty_vpa,
        failure_domain=request.failure_domain,
        payee_type=request.payee_type,
        channel=request.channel,
        sender_device_fingerprint=request.sender_device_fingerprint,
        sender_os_generation=request.sender_os_generation,
        balance_after_paise=request.balance_after_paise,
    )
    try:
        validate_side(upi_side)
    except ValueError as error:
        raise ApiError(
            422, "invalid_body", "Transaction side is inconsistent: check side, bank ids, status and failure_domain"
        ) from error

    stored = await record_upi_side(connection, upi_side, ingestion_clock=ingestion_clock)
    response = TransactionResponse(
        transaction_id=stored.transaction_id,
        event_id=stored.event_id,
        was_replay=stored.was_replay,
    )
    return 201, response.model_dump(mode="json")


async def record_account_event(
    connection: asyncpg.Connection,
    bank_id: str,
    request: AccountEventRequest,
    ingestion_clock: Clock | None = None,
) -> tuple[int, dict[str, Any]]:
    """
    WHAT: Persists an account life-cycle security or provisioning event into bank_account_events.
    If the event identifier is already recorded for this bank, it ignores the duplicate and answers 200;
    otherwise, it inserts the new record and answers 201.

    WHY: Encapsulates account event persistence logic for use across HTTP routers and internal connectors.

    Args:
        connection: Active bank-scoped database connection.
        bank_id: Commercial bank identifier.
        request: Validated AccountEventRequest model.
        ingestion_clock: Optional domain ingestion clock for stamping arrival_time.

    Returns:
        Tuple of status code (200 on duplicate, 201 on new insert) and response body dictionary.
    """
    # GUARD 1: When an ingestion clock is provided, arrival_time must be set and aware.
    arrival_time: datetime | None = None
    if ingestion_clock is not None:
        now = ingestion_clock.now_ist()
        if now is None or now.tzinfo is None or now.tzinfo.utcoffset(now) is None:
            raise ValueError(f"ingestion_clock must provide timezone-aware datetime, got {now!r}")
        arrival_time = now

    details_json = orjson.dumps(request.details).decode("utf-8")
    inserted_id = await connection.fetchval(
        """
        INSERT INTO bank_account_events (bank_id, event_id, account_id, kind, event_time, details, arrival_time, phone)
        VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7, $8)
        ON CONFLICT (bank_id, event_id) DO NOTHING
        RETURNING id
        """,
        bank_id,
        request.event_id,
        request.account_id,
        request.kind,
        request.event_time,
        details_json,
        arrival_time,
        request.details.get("phone"),
    )
    duplicate = inserted_id is None
    response = AccountEventResponse(event_id=request.event_id, duplicate=duplicate)
    return (200 if duplicate else 201), response.model_dump(mode="json")


async def record_complaint(
    connection: asyncpg.Connection,
    bank_id: str,
    request: ComplaintRequest,
    ingestion_clock: Clock | None = None,
) -> tuple[int, dict[str, Any]]:
    """
    WHAT: Stores a customer fraud complaint referencing one or more payment identifiers into bank_complaints.
    If the complaint identifier already exists for this bank, it raises an ApiError(409).

    WHY: Standardizes fraud complaint ingestion across external HTTP endpoints and in-process simulation connectors.

    Args:
        connection: Active bank-scoped database connection.
        bank_id: Commercial bank identifier.
        request: Validated ComplaintRequest model.
        ingestion_clock: Optional domain ingestion clock. When provided, stamps arrival_time from
            ingestion_clock.now_ist(); when omitted/None, stores NULL per Ground Rule 13.

    Returns:
        Tuple of status code (201) and response body dictionary.

    Raises:
        ApiError: 409 'duplicate_record' if a complaint with this complaint_id already exists.
    """
    arrival_time = ingestion_clock.now_ist() if ingestion_clock is not None else None
    try:
        await connection.execute(
            """
            INSERT INTO bank_complaints (
                bank_id, complaint_id, complainant_account, reported_account, reported_bank_id,
                payment_ids, claimed_type, received_at, arrival_time
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            """,
            bank_id,
            request.complaint_id,
            request.complainant_account,
            request.reported_account,
            request.reported_bank_id,
            request.payment_ids,
            request.claimed_type,
            request.received_at,
            arrival_time,
        )
    except asyncpg.UniqueViolationError as error:
        if error.constraint_name != COMPLAINT_UNIQUE_CONSTRAINT:
            raise
        raise ApiError(409, "duplicate_record", "A record with this id already exists") from error
    return 201, ComplaintResponse(complaint_id=request.complaint_id).model_dump(mode="json")


async def request_trace(connection: asyncpg.Connection, bank_id: str, complaint: ComplaintRequest) -> int:
    """
    Writes down that the payments of a complaint must be traced, as the ledger stood when the bank received it.

    The run is the first part of a payment id. A payment id without one gives a trace that finds no such payment and
    fails with that reason; the complaint itself is still stored.

    Returns:
        The trace's id.
    """
    run_id = complaint.payment_ids[0].split("-", 1)[0]
    disputed = [Disputed(payment_id) for payment_id in complaint.payment_ids]
    return await start_trace(connection, run_id, bank_id, complaint.complaint_id, disputed, complaint.received_at)


async def store_complaint(
    connection: asyncpg.Connection,
    bank_id: str,
    complaint: ComplaintRequest,
    *,
    trace: bool,
    ingestion_clock: Clock | None = None,
) -> tuple[int, dict[str, Any]]:
    """
    Purpose:
        Stores a complaint and, when tracing is on, writes down that its payments must be traced. The HTTP route and
        InProcessBankClient both call this, so a complaint leads to the same trace whichever way it came in.

    Inputs:
        connection: An open connection with the bank's rights, inside the caller's transaction.
        bank_id: The bank that received the complaint.
        complaint: The checked complaint.
        trace: Whether to start a trace. The caller decides: the route from MONEY_TRACER_ENABLED, the in-process
            client from its own option.
        ingestion_clock: Stamps the arrival time, for runs on a world clock.

    Returns:
        The status code and the answer for the bank.

    Side effects / errors:
        Writes one complaint and at most one trace in the same transaction. When the trace cannot be written the error
        is passed on, so the caller's transaction ends without the complaint: no stored complaint can miss its trace.
    """
    answer = await record_complaint(connection, bank_id, complaint, ingestion_clock=ingestion_clock)
    if trace:
        await request_trace(connection, bank_id, complaint)
    return answer


async def record_withdrawal(
    pool_or_conn: asyncpg.Pool | asyncpg.Connection,
    bank_id: str,
    request: WithdrawalRequest,
    ingestion_clock: Clock | None = None,
) -> tuple[bool, Any]:
    """
    WHAT: Persists an ATM or branch cash withdrawal into bank_withdrawals.
    Returns (True, row) if inserted, (False, row) if duplicate.
    Run under the same bank tenant role / app.bank_id setting as other bank writes.

    Args:
        pool_or_conn: Active connection pool or connection.
        bank_id: Authorized commercial bank identifier.
        request: Validated WithdrawalRequest model.
        ingestion_clock: Optional domain ingestion clock for stamping arrival_time.

    Returns:
        Tuple of (inserted_boolean, row_record).
    """
    if request.bank_id != bank_id:
        raise ApiError(422, "invalid_body", "bank_id must match authenticated bank")

    # GUARD 1: When an ingestion clock is provided, arrival_time must be set and aware.
    arrival_time: datetime | None = None
    if ingestion_clock is not None:
        now = ingestion_clock.now_ist()
        if now is None or now.tzinfo is None or now.tzinfo.utcoffset(now) is None:
            raise ValueError(f"ingestion_clock must provide timezone-aware datetime, got {now!r}")
        arrival_time = now

    async def _execute_insert(conn: asyncpg.Connection) -> tuple[bool, Any]:
        row = await conn.fetchrow(
            """
            INSERT INTO bank_withdrawals (
                bank_id, withdrawal_id, account_id, channel, amount_paise,
                status, failure_domain, event_time, balance_after_paise,
                arrival_time
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
            ON CONFLICT (bank_id, withdrawal_id) DO NOTHING
            RETURNING *
            """,
            bank_id,
            request.withdrawal_id,
            request.account_id,
            request.channel,
            request.amount_paise,
            request.status,
            request.failure_domain,
            request.event_time,
            request.balance_after_paise,
            arrival_time,
        )
        if row is not None:
            return True, row
        existing = await conn.fetchrow(
            "SELECT * FROM bank_withdrawals WHERE bank_id = $1 AND withdrawal_id = $2",
            bank_id,
            request.withdrawal_id,
        )
        return False, existing

    if isinstance(pool_or_conn, asyncpg.Pool):
        async with pool_or_conn.acquire() as connection:
            async with bank_scoped_transaction(connection, bank_id) as scoped:
                return await _execute_insert(scoped)
    return await _execute_insert(pool_or_conn)


def parse_raw_body(body_bytes: bytes, model_class: type[ModelT]) -> ModelT:
    """
    WHAT: Parses raw JSON bytes into a validated Pydantic model instance.
    If validation fails, it extracts error locations and raises an ApiError(422, 'invalid_body').

    WHY: Ensures identical body validation logic and error structures between the HTTP parser and InProcessBankClient.

    Args:
        body_bytes: Raw JSON payload bytes to validate.
        model_class: Target Pydantic model class.

    Returns:
        Validated model instance.

    Raises:
        ApiError: 422 'invalid_body' naming the offending field locations without echoing raw input values.
    """
    try:
        return model_class.model_validate_json(body_bytes)
    except ValidationError as error:
        locations: list[str] = []
        for problem in error.errors():
            location = ".".join(str(part) for part in problem["loc"]) or "body"
            if location not in locations:
                locations.append(location)
        raise ApiError(422, "invalid_body", f"Validation failed at: {', '.join(locations)}") from error


class InProcessBankClient:
    """
    WHAT: In-process client for commercial banks calling bank API routes directly without network overhead.
    It validates request body bytes using official Pydantic models, computes matching SHA-256 request hashes,
    and executes service functions under bank-scoped idempotency control.

    WHY: Level 14c connector integration requires simulation components to feed bank telemetry into the API
    datastore with full schema validation and idempotency guarantees, but without the latency, network
    transports, cryptographic signing, and nonce management overhead of HTTP endpoints.

    Note: InProcessBankClient operates entirely in-memory within the trusted application process.
    It does not sign requests and records no nonces because there is no transport layer to protect against replay.
    """

    def __init__(
        self,
        pool: asyncpg.Pool,
        bank_id: str,
        clock: Clock,
        *,
        redis_client: Any = None,
        decision_clock: Any = None,
        settings: Any = None,
        screener: Any = None,
        ingestion_clock: Clock | None = None,
        run_scoped_watermarks: bool = False,
        decision_feature_logging: bool | None = None,
        dpip_key: str | None = None,
        payment_scorer: PaymentScorer | None = None,
        payment_calibrator: PaymentCalibrator | None = None,
        trace_complaints: bool = False,
    ) -> None:
        """
        Initializes an in-process client instance.

        Args:
            pool: Connection pool for tenant-scoped database access.
            bank_id: Authorized commercial bank identifier.
            clock: Clock providing transport timestamps for idempotency expiration.
            redis_client: Optional Redis client for feature computation and the payee view.
            decision_clock: Optional decision evaluation clock.
            settings: Optional AccountFeaturesSettings.
            screener: Optional RegistryScreener instance.
            ingestion_clock: Optional domain ingestion clock for stamping arrival_time.
            run_scoped_watermarks: Whether to read run-scoped watermarks on the decisions branch.
            decision_feature_logging: Optional override for decision feature logging on decisions branch.
            dpip_key: Optional DPIP key for registry screening; None falls back to config.dpip_participant_key.
            payment_scorer: The scorer a models_with_fallback bank asks on replay and fast runs. A-076 (b) says
                the offline path honours no deadline and no in-flight cap, so the caller builds it with
                enforce_latency_limits=False; a timing-dependent answer would break replay determinism.
            payment_calibrator: The shipped calibrator, used to store the calibrated score of a model answer.
            trace_complaints: Whether a complaint starts a money trace. Only this option decides it. The setting
                MONEY_TRACER_ENABLED is for the HTTP route: a switch left on in the environment must not change what
                a replay or a dataset build stores.

        Raises:
            ValueError: If payment_scorer enforces the live latency limits. A-076 (b) keeps no deadline and no
                in-flight cap on the in-process path, so a scorer built for live serving is refused here.
        """
        if payment_scorer is not None and payment_scorer.enforces_latency_limits:
            raise ValueError(
                "InProcessBankClient needs a scorer built with enforce_latency_limits=False: a deadline would "
                "make the in-process answer depend on timing (A-076 (b))"
            )
        self._pool = pool
        self._bank_id = bank_id
        self._clock = clock
        self._redis_client = redis_client
        self._decision_clock = decision_clock
        self._settings = settings
        self._screener = screener
        self._dpip_key = dpip_key
        self._ingestion_clock = ingestion_clock
        self._run_scoped_watermarks = run_scoped_watermarks
        self._decision_feature_logging = decision_feature_logging
        self._payment_scorer = payment_scorer
        self._payment_calibrator = payment_calibrator
        self._trace_complaints = trace_complaints

    async def post(self, path: str, body_bytes: bytes, idempotency_key: str) -> IdempotentOutcome:
        """
        WHAT: Dispatches an in-process POST operation to the corresponding bank service function.
        It parses body_bytes using the matching request model, derives the request_hash, and invokes
        run_idempotent_operation.

        Args:
            path: Relative API endpoint path (e.g. '/v1/decisions', '/v1/transactions',
                '/v1/account-events', '/v1/complaints').
            body_bytes: Raw UTF-8 JSON request body bytes.
            idempotency_key: Client-provided idempotency key string.

        Returns:
            An IdempotentOutcome record containing status, response body, and replayed flag.

        Raises:
            ValueError: If path is not recognized among supported in-process routes.
            ApiError: If body validation fails (422) or idempotency conflict occurs (409).
        """
        # Groups the decision stage spans of this request (A-077); other paths open no stages inside it.
        with decision_trace():
            return await self._post_in_trace(path, body_bytes, idempotency_key)

    async def _post_in_trace(self, path: str, body_bytes: bytes, idempotency_key: str) -> IdempotentOutcome:
        """The body of post(); see there for arguments, result and errors."""
        if path == "/v1/decisions":
            decision_model = parse_raw_body(body_bytes, DecisionRequest)
            dpip_key = self._dpip_key
            if dpip_key is None and config.dpip_participant_key is not None:
                dpip_key = config.dpip_participant_key.get_secret_value()

            # A-076 (e): build the feature row before the idempotency call, exactly like the HTTP route does.
            # A models bank needs the row even when shadow logging is off, because the row is the model's input.
            scoring_mode = DECISION_SCORING_MODES[self._bank_id]
            feature_logging_enabled = (
                True if scoring_mode == "models_with_fallback" else self._decision_feature_logging
            )
            with stage(FEATURE_COMPUTE):
                feature_row = await compute_decision_features(
                    self._bank_id,
                    decision_model,
                    redis_client=self._redis_client,
                    decision_clock=self._decision_clock,
                    settings=self._settings,
                    screener=self._screener,
                    dpip_key=dpip_key,
                    run_scoped_watermarks=self._run_scoped_watermarks,
                    feature_logging_enabled=feature_logging_enabled,
                )
            verdict = await decide_for_transaction(
                bank_id=self._bank_id,
                request=decision_model,
                feature_row=feature_row,
                redis_client=self._redis_client,
                scorer=self._payment_scorer,
            )

            async def handler(connection: asyncpg.Connection) -> tuple[int, dict[str, Any]]:
                with stage(ACTION):
                    return await record_decision(
                        connection,
                        self._bank_id,
                        decision_model,
                        feature_row=feature_row,
                        verdict=verdict,
                        calibrator=self._payment_calibrator,
                    )

        elif path == "/v1/transactions":
            tx_model = parse_raw_body(body_bytes, TransactionSideRequest)

            async def handler(connection: asyncpg.Connection) -> tuple[int, dict[str, Any]]:
                return await record_transaction(
                    connection, self._bank_id, tx_model, ingestion_clock=self._ingestion_clock
                )

        elif path == "/v1/account-events":
            acct_model = parse_raw_body(body_bytes, AccountEventRequest)

            async def handler(connection: asyncpg.Connection) -> tuple[int, dict[str, Any]]:
                return await record_account_event(
                    connection, self._bank_id, acct_model, ingestion_clock=self._ingestion_clock
                )

        elif path == "/v1/complaints":
            complaint_model = parse_raw_body(body_bytes, ComplaintRequest)

            async def handler(connection: asyncpg.Connection) -> tuple[int, dict[str, Any]]:
                return await store_complaint(
                    connection,
                    self._bank_id,
                    complaint_model,
                    trace=self._trace_complaints,
                    ingestion_clock=self._ingestion_clock,
                )

        elif path == "/v1/withdrawals":
            withdrawal_model = parse_raw_body(body_bytes, WithdrawalRequest)

            async def handler(connection: asyncpg.Connection) -> tuple[int, dict[str, Any]]:
                inserted, _ = await record_withdrawal(
                    connection, self._bank_id, withdrawal_model, ingestion_clock=self._ingestion_clock
                )
                status_code = 201 if inserted else 200
                resp_status: Literal["recorded", "duplicate"] = "recorded" if inserted else "duplicate"
                resp = WithdrawalResponse(
                    status=resp_status,
                    withdrawal_id=withdrawal_model.withdrawal_id,
                    bank_id=self._bank_id,
                )
                return status_code, resp.model_dump(mode="json")

        else:
            raise ValueError(f"Unknown in-process path: {path!r}")

        request_hash = hash_request("POST", path, body_bytes)
        now = self._clock.now_ist()

        return await run_idempotent_operation(
            pool=self._pool,
            bank_id=self._bank_id,
            idempotency_key=idempotency_key,
            request_hash=request_hash,
            now=now,
            handler=handler,
        )

    async def record_withdrawal(
        self,
        withdrawal: WithdrawalRequest | dict[str, Any] | bytes,
        idempotency_key: str,
    ) -> IdempotentOutcome:
        """Records an ATM or branch withdrawal idempotently."""
        if isinstance(withdrawal, bytes):
            body_bytes = withdrawal
        elif isinstance(withdrawal, dict):
            body_bytes = orjson.dumps(withdrawal)
        else:
            body_bytes = orjson.dumps(withdrawal.model_dump(mode="json"))
        return await self.post("/v1/withdrawals", body_bytes, idempotency_key)
