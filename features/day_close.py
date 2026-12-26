# File: features/day_close.py
# Purpose: Level 19d day-close step that scores one bank's finished day and writes payee-risk keys (A-075 c).
"""
WHAT:
    Closes one bank's simulation day. For the accounts that were active in that day it writes the
    day's account snapshots, scores every snapshot with the Run A account model served by Triton in
    batches of at most the model's own max_batch_size, counts the serving rules that fire on the very
    same feature values, and stores one payee-risk entry per account in Redis.

WHY:
    A-075 (c): payment decisions must read a pre-computed payee risk instead of computing account
    features inside the payment path. The day-close step is that pre-computation. It is guarded by a
    Redis lock per run + bank + day so a day is closed once; if Triton fails the step raises before it
    writes any payee-risk entry, so the day stays retryable and yesterday's keys stay in place.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from decisions.rules_config import RulesConfig, load_serving_rules_config
from decisions.rules_engine import evaluate_rules
from features.account_keys import AccountFeaturesSettings, get_default_settings
from features.account_snapshots import (
    account_feature_names,
    compute_snapshot_values,
    select_daily_snapshot_accounts,
    write_account_snapshots,
)
from features.payee_risk_store import resolve_payee_risk_account_model, write_payee_risk

logger = logging.getLogger(__name__)

__all__ = [
    "DayCloseResult",
    "PayeeRiskScorer",
    "ScoredAccount",
    "TritonAccountScorer",
    "account_score_matrix",
    "build_payee_risk_scorer",
    "close_bank_day",
    "load_triton_account_max_batch_size",
    "payee_risk_lock_key",
    "score_accounts_at",
    "score_feature_rows",
]

MODEL_NAME = "mule_account_xgb"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_CONFIG_PATH = REPO_ROOT / "serving" / "model_repository" / MODEL_NAME / "config.pbtxt"

_MAX_BATCH_PATTERN = re.compile(r"^\s*max_batch_size\s*:\s*(\d+)\s*$", re.MULTILINE)


class PayeeRiskScorer(Protocol):
    """The only thing the day-close step needs from a scorer: raw probabilities for a batch of rows."""

    async def score(self, rows: list[list[float]]) -> list[float]:
        """Return one raw account-model probability per input row, in the same order."""
        ...


def load_triton_account_max_batch_size(config_path: Path | str | None = None) -> int:
    """
    WHAT: Reads max_batch_size from the served account model's Triton config.pbtxt.

    WHY: A-075 (c) says batches never exceed the model's own limit. The limit is read from the model
    repository file Triton itself reads, never copied or hardcoded, so the two cannot drift apart.

    Args:
        config_path: Optional path to config.pbtxt; defaults to the mule_account_xgb model's file.

    Returns:
        The configured positive batch limit.

    Raises:
        FileNotFoundError: If the model config file is missing.
        ValueError: If the file does not declare exactly one positive max_batch_size.
    """
    path = DEFAULT_MODEL_CONFIG_PATH if config_path is None else Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Triton model config not found: {path}")
    text = path.read_text(encoding="utf-8")
    matches = _MAX_BATCH_PATTERN.findall(text)
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one max_batch_size line in {path}, found {len(matches)}"
        )
    value = int(matches[0])
    if value <= 0:
        raise ValueError(f"max_batch_size must be positive in {path}, got {value}")
    return value


def payee_risk_lock_key(
    run_id: str,
    bank_id: str,
    boundary: datetime,
    key_prefix: str | None = None,
) -> str:
    """
    WHAT: Builds the Redis lock key for one run + bank + day of day-close work.

    WHY: A-075 (c) asks for one lock per run + bank + day so the step runs once. The day part is the
    boundary written in UTC with no separators, so it is stable and cannot be confused with the colons
    of the payee-risk key namespace.

    Args:
        run_id: Simulation or production run identifier.
        bank_id: Tenant commercial bank identifier.
        boundary: The IST midnight that ends the day being closed.
        key_prefix: Optional namespace prefix; defaults to the account_features key_prefix.

    Returns:
        The lock key string.
    """
    prefix = key_prefix if key_prefix is not None else get_default_settings().key_prefix
    moment = boundary if boundary.tzinfo is not None else boundary.replace(tzinfo=timezone.utc)
    day_label = moment.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}:{run_id}:{bank_id}:payee_risk_lock:{day_label}"


def _model_value(value: Any, name: str) -> float:
    """
    WHAT: Converts one stored feature value into the float the account model expects.

    WHY: The model was trained with missing values left missing, so None becomes NaN rather than a
    guessed zero. A non-numeric stored value is refused by name instead of being coerced.
    """
    if value is None:
        return float("nan")
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    raise ValueError(f"Feature {name!r} must be numeric or None; got {value!r}")


def stored_snapshot_features(row: Any) -> dict[str, Any]:
    """
    WHAT: Turns one stored account_snapshots feature_values array into a name -> value mapping.

    WHY: The stored array carries no names, only positions, so it must be read against
    account_feature_names(). A row of the wrong length cannot be read at all and is refused.

    Args:
        row: One stored JSON array (string, bytes) or already-decoded list of feature values.

    Returns:
        One value per account feature name; a stored null stays None.

    Raises:
        ValueError: If the row is not a list of exactly the stored feature count.
    """
    names = account_feature_names()
    values = json.loads(row) if isinstance(row, (str, bytes)) else row
    if not isinstance(values, list) or len(values) != len(names):
        raise ValueError(
            f"Stored snapshot row has {len(values) if isinstance(values, list) else 'no'} values; "
            f"expected {len(names)} account feature values"
        )
    return dict(zip(names, values, strict=True))


def account_score_matrix(
    feature_rows: Sequence[Mapping[str, Any]],
) -> list[list[float]]:
    """
    WHAT: Projects stored account features onto the account model's frozen Run A feature order.

    WHY: Snapshots are stored in account_feature_names() order, while Triton expects the order of
    account_model_feature_names(). Projecting by name keeps both contracts in step, and a missing model
    feature is an error rather than a silent zero column.

    Args:
        feature_rows: One name -> value mapping per account, from stored_snapshot_features().

    Returns:
        One list of floats per account, in account_model_feature_names() order.

    Raises:
        ValueError: If a model feature is absent from a row, or a value is not numeric.
    """
    from decisions.mule_account_model import account_model_feature_names

    model_names = account_model_feature_names()
    matrix: list[list[float]] = []
    for features in feature_rows:
        missing = [name for name in model_names if name not in features]
        if missing:
            raise ValueError(
                f"Account model features absent from a stored snapshot row: {sorted(missing)}"
            )
        matrix.append([_model_value(features[name], name) for name in model_names])
    return matrix


class TritonAccountScorer:
    """
    WHAT: Scores account rows with the Run A account model over Triton's HTTP protocol.

    WHY: A-074 (f) fixes tritonclient HTTP with binary tensor data and one client per process reused
    across calls. tritonclient is imported lazily so the replay and API import paths never need it;
    it is already pinned in requirements-ml.txt and is deliberately not added anywhere else.
    """

    def __init__(self, url: str, model_name: str = MODEL_NAME) -> None:
        """
        WHAT: Opens the reusable HTTP client for one Triton server.

        Args:
            url: Triton HTTP endpoint, host and port (for example "localhost:8000").
            model_name: Served model name; it must match the model repository folder.
        """
        import tritonclient.http as http_client

        if not isinstance(url, str) or not url:
            raise ValueError(f"Triton URL must be a non-empty string, got {url!r}")
        self._model_name = model_name
        self._client = http_client.InferenceServerClient(url=url)
        self._call_lock = asyncio.Lock()
        # One thread of its own, used for every call. The connection belongs to the thread that opened it: used from
        # another one it fails with "cannot switch to a different thread". asyncio.to_thread takes any free thread.
        self._thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="account-scorer")

    async def score(self, rows: list[list[float]]) -> list[float]:
        """
        WHAT: Sends one batch to Triton and returns the raw P(1) probability of every row.

        WHY: The HTTP client is synchronous, so the blocking call runs in the scorer's own thread; one lock
        keeps a single client to one in-flight request at a time.
        """
        async with self._call_lock:
            return await asyncio.get_running_loop().run_in_executor(self._thread, self._score_blocking, rows)

    def _score_blocking(self, rows: list[list[float]]) -> list[float]:
        """
        WHAT: Builds the binary FP32 input tensor, calls Triton, and reads the probabilities output.
        """
        import tritonclient.http as http_client
        from geventhttpclient.response import HTTPConnectionClosed  # the network library inside tritonclient

        matrix = np.asarray(rows, dtype=np.float32)
        infer_input = http_client.InferInput("input", matrix.shape, "FP32")
        infer_input.set_data_from_numpy(matrix, binary_data=True)
        outputs = [http_client.InferRequestedOutput("probabilities", binary_data=True)]
        try:
            result = self._client.infer(self._model_name, [infer_input], outputs=outputs)
        except (HTTPConnectionClosed, ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            # The client keeps one connection open between two calls, and the model server closes it after a quiet
            # time, for example during the hours before the day close. We only notice when we send the next request.
            # Asking once more opens a new connection. That is safe because a score is only calculated and changes
            # nothing on the server. A second failure is a real one and is passed on.
            logger.info("the model server had closed the idle connection; asking again on a new one")
            result = self._client.infer(self._model_name, [infer_input], outputs=outputs)
        probabilities = result.as_numpy("probabilities")
        scores = [float(row[1]) for row in probabilities]
        if len(scores) != len(rows):
            raise ValueError(
                f"Triton returned {len(scores)} scores for {len(rows)} rows from model {self._model_name!r}"
            )
        return scores


def build_payee_risk_scorer(
    settings: AccountFeaturesSettings | None = None,
) -> TritonAccountScorer:
    """
    WHAT: Builds the Triton HTTP scorer the live bank pipeline uses for day-close scoring.

    WHY: A-075 (d): the live pipeline holds one scorer for its whole run, and that scorer's address is
    the configured payee_risk_triton_http_url, so the production address lives in config and not in code.

    Args:
        settings: Account feature settings; defaults to the repository configuration.

    Returns:
        A scorer pointed at the configured Triton HTTP endpoint.

    Raises:
        ValueError: If the configured endpoint is empty.
    """
    acct_settings = get_default_settings() if settings is None else settings
    return TritonAccountScorer(acct_settings.payee_risk_triton_http_url)


@dataclass(frozen=True)
class DayCloseResult:
    """
    WHAT: What one day-close call did, for logging and tests.

    Fields:
        run_id / bank_id / snapshot_time: the day being closed.
        lock_acquired: False when another worker already holds this run + bank + day lock.
        accounts_selected: accounts active in the day.
        snapshots_written: new account_snapshots rows inserted (0 when they already existed).
        accounts_scored: accounts that received a payee-risk entry.
    """

    run_id: str
    bank_id: str
    snapshot_time: datetime
    lock_acquired: bool
    accounts_selected: int
    snapshots_written: int
    accounts_scored: int


@dataclass(frozen=True)
class ScoredAccount:
    """
    Purpose:
        What the account model and the serving rules said about one account at one moment.

    Fields:
        account_id: The account that was scored.
        raw_score: The account model's probability before calibration, from 0 to 1.
        rules_fired: How many serving rules fired on the same feature values.
    """

    account_id: str
    raw_score: float
    rules_fired: int


async def score_feature_rows(
    account_ids: Sequence[str],
    feature_rows: Sequence[Mapping[str, Any]],
    *,
    scorer: PayeeRiskScorer,
    rules_config: RulesConfig | None = None,
) -> list[ScoredAccount]:
    """
    Purpose:
        Turns feature rows into scores. This is the one place where accounts are scored: the day close and live
        scoring (A-079) both call it, so the same features always get the same score.

    Inputs:
        account_ids: The accounts, in the same order as feature_rows.
        feature_rows: One name -> value mapping per account, from stored_snapshot_features().
        scorer: Object with an async score(rows) returning one raw probability per row.
        rules_config: Serving rules; defaults to the frozen tuned serving rules.

    Key logic:
        1. Put every row in the column order the account model was trained with.
        2. Send the rows to the model in batches of at most its own max_batch_size.
        3. Count the serving rules that fire on the very same values.

    Returns:
        One ScoredAccount per row, in the same order.

    Side effects / errors:
        Calls the scorer and stores nothing, so a caller that writes only after this returns can never store half
        of a failed run. Raises ValueError for a missing feature, a wrong number of scores or a score that is not a
        number. The scorer's own errors are passed on.
    """
    matrix = account_score_matrix(feature_rows)
    scoring_rules = load_serving_rules_config() if rules_config is None else rules_config
    max_batch = load_triton_account_max_batch_size()

    scored: list[ScoredAccount] = []
    for start in range(0, len(matrix), max_batch):
        batch_matrix = matrix[start : start + max_batch]
        scores = await scorer.score(batch_matrix)
        if len(scores) != len(batch_matrix):
            raise ValueError(
                f"Scorer returned {len(scores)} scores for {len(batch_matrix)} rows"
            )
        batch_accounts = account_ids[start : start + max_batch]
        batch_features = feature_rows[start : start + max_batch]
        for account_id, features, score in zip(batch_accounts, batch_features, scores, strict=True):
            if not math.isfinite(score):
                raise ValueError(
                    f"Scorer returned a non-finite score for account {account_id!r}"
                )
            rules_fired = evaluate_rules(features, scoring_rules).score
            scored.append(ScoredAccount(account_id, score, rules_fired))
    return scored


async def score_accounts_at(
    redis_client: Any,
    *,
    run_id: str,
    bank_id: str,
    moments: Mapping[str, datetime],
    arrival_cutoff: datetime,
    scorer: PayeeRiskScorer,
    settings: AccountFeaturesSettings | None = None,
    rules_config: RulesConfig | None = None,
) -> list[ScoredAccount]:
    """
    Purpose:
        Scores accounts as they stood at any moment, without waiting for the day to close (A-079). For the same
        moment and the same watermark the answer is the one the day close would store.

    Inputs:
        redis_client: Client holding the account state that ingestion keeps up to date.
        run_id, bank_id: The run and the bank the accounts belong to.
        moments: The accounts to score, each with the moment to look at, in event time. Later events are left out.
        arrival_cutoff: The bank's ingestion watermark. Events that arrived later are left out. The caller must
            wait until it has passed the event it wants in the score; this function does not check that.
        scorer, settings, rules_config: As for close_bank_day.

    Returns:
        One ScoredAccount per account, in the order given.

    Side effects / errors:
        Reads Redis and calls the scorer. Writes nothing: no account_snapshots row, because that table holds only
        daily and full snapshots, and no Redis key. Raises what score_feature_rows raises.
    """
    acct_settings = get_default_settings() if settings is None else settings
    # A-075 (a): only Run A is served, for live scores too.
    resolve_payee_risk_account_model(acct_settings.payee_risk_account_model)
    feature_rows = [
        stored_snapshot_features(
            compute_snapshot_values(
                redis_client,
                run_id=run_id,
                bank_id=bank_id,
                account_id=account_id,
                snapshot_time=moment,
                arrival_cutoff=arrival_cutoff,
                settings=acct_settings,
            )
        )
        for account_id, moment in moments.items()
    ]
    return await score_feature_rows(
        list(moments), feature_rows, scorer=scorer, rules_config=rules_config
    )


async def _release_lock(redis_client: Any, lock_key: str, token: str) -> None:
    """
    WHAT: Deletes the lock key only while it still holds this call's token.

    WHY: Releasing someone else's lock would let two workers score the same day. A mismatched token
    means the lease expired and another worker owns it, so this call leaves the key alone.
    """
    held = redis_client.get(lock_key)
    if isinstance(held, bytes):
        held = held.decode("utf-8")
    if held == token:
        redis_client.delete(lock_key)


async def close_bank_day(
    pg: Any,
    redis_client: Any,
    *,
    run_id: str,
    bank_id: str,
    boundary: datetime,
    scorer: PayeeRiskScorer,
    settings: AccountFeaturesSettings | None = None,
    rules_config: RulesConfig | None = None,
    run_scoped_watermarks: bool = True,
) -> DayCloseResult:
    """
    WHAT: Closes one bank's day exactly as A-075 (c) describes.

    Steps:
        1. Refuse an account model this deployment may not serve (run_b raises).
        2. Take the run + bank + day Redis lock; if another worker holds it, do nothing.
        3. Select the accounts active in [boundary - 1 day, boundary) and write their snapshots.
        4. Read those snapshot rows back and score them in batches of at most max_batch_size.
        5. Count the serving rules fired on each row's own feature values.
        6. Only after every batch scored, write one payee-risk entry per account.

    WHY: Steps 4-6 are ordered so a Triton failure raises before any Redis key is written: the day
    stays retryable and the previous day's keys remain readable.

    Args:
        pg: PostgreSQL connection for the run's workspace.
        redis_client: Redis client holding the run's account state and payee-risk keys.
        run_id: Run identifier.
        bank_id: Bank identifier.
        boundary: The IST midnight ending the day to close; also the snapshot_time.
        scorer: Object with an async score(rows) returning one raw probability per row.
        settings: Account feature settings; defaults to the repository configuration.
        rules_config: Serving rules; defaults to the frozen tuned serving rules.
        run_scoped_watermarks: True (replay) reads the run's own watermarks; False (a live plant) reads
            the shared ones, which are the only ones live ingestion writes.

    Returns:
        DayCloseResult describing the work done.

    Raises:
        ValueError: On an unservable account model, a malformed snapshot row, or an unusable score.
        Exception: Any Triton or database failure, before payee-risk keys are written.
    """
    acct_settings = get_default_settings() if settings is None else settings
    # A-075 (a): only Run A is served; a configured run_b raises "Run B is not served" here.
    resolve_payee_risk_account_model(acct_settings.payee_risk_account_model)

    lock_key = payee_risk_lock_key(
        run_id, bank_id, boundary, key_prefix=acct_settings.key_prefix
    )
    token = f"{run_id}:{bank_id}:{boundary.isoformat()}"
    acquired = redis_client.set(
        lock_key,
        token,
        nx=True,
        ex=acct_settings.payee_risk_lock_ttl_seconds,
    )
    if not acquired:
        logger.info(
            "day close skipped for run %s bank %s at %s: lock held by another worker",
            run_id,
            bank_id,
            boundary.isoformat(),
        )
        return DayCloseResult(
            run_id=run_id,
            bank_id=bank_id,
            snapshot_time=boundary,
            lock_acquired=False,
            accounts_selected=0,
            snapshots_written=0,
            accounts_scored=0,
        )

    try:
        day_start = boundary - timedelta(days=1)
        account_ids = await select_daily_snapshot_accounts(
            pg,
            run_id=run_id,
            bank_id=bank_id,
            day_start=day_start,
            day_end=boundary,
        )
        if not account_ids:
            logger.info(
                "day close for run %s bank %s at %s found no active accounts",
                run_id,
                bank_id,
                boundary.isoformat(),
            )
            return DayCloseResult(
                run_id=run_id,
                bank_id=bank_id,
                snapshot_time=boundary,
                lock_acquired=True,
                accounts_selected=0,
                snapshots_written=0,
                accounts_scored=0,
            )

        snapshots_written = await write_account_snapshots(
            pg,
            redis_client,
            run_id=run_id,
            bank_id=bank_id,
            snapshot_time=boundary,
            snapshot_kind="daily",
            account_ids=account_ids,
            settings=acct_settings,
            run_scoped_watermarks=run_scoped_watermarks,
        )

        rows = await pg.fetch(
            """
            SELECT account_id, feature_values
            FROM account_snapshots
            WHERE bank_id = $1 AND run_id = $2 AND snapshot_time = $3 AND snapshot_kind = 'daily'
            ORDER BY account_id
            """,
            bank_id,
            run_id,
            boundary,
        )
        if not rows:
            raise ValueError(
                f"No account_snapshots rows found for run {run_id!r} bank {bank_id!r} "
                f"at {boundary.isoformat()} after writing {len(account_ids)} accounts"
            )

        active = set(account_ids)
        missing_rows = sorted(active - {str(row["account_id"]) for row in rows})
        if missing_rows:
            raise ValueError(
                f"Snapshot rows missing for {len(missing_rows)} active accounts in run {run_id!r} "
                f"bank {bank_id!r} at {boundary.isoformat()}: {missing_rows[:10]}"
            )

        feature_rows = [stored_snapshot_features(row["feature_values"]) for row in rows]
        scored_accounts = await score_feature_rows(
            [str(row["account_id"]) for row in rows],
            feature_rows,
            scorer=scorer,
            rules_config=rules_config,
        )

        for scored in scored_accounts:
            write_payee_risk(
                redis_client,
                run_id,
                bank_id,
                scored.account_id,
                boundary,
                scored.raw_score,
                scored.rules_fired,
                key_prefix=acct_settings.key_prefix,
            )

        logger.info(
            "day close run %s bank %s at %s: %d accounts, %d snapshots written, %d payee-risk keys",
            run_id,
            bank_id,
            boundary.isoformat(),
            len(account_ids),
            snapshots_written,
            len(scored_accounts),
        )
        return DayCloseResult(
            run_id=run_id,
            bank_id=bank_id,
            snapshot_time=boundary,
            lock_acquired=True,
            accounts_selected=len(account_ids),
            snapshots_written=snapshots_written,
            accounts_scored=len(scored_accounts),
        )
    finally:
        await _release_lock(redis_client, lock_key, token)

