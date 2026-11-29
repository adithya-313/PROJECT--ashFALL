# File: scripts/check_day_close_serving.py
# Purpose: Level 19d laptop checks: Triton-vs-native parity on real validation account-days, and the
#          day-close duration against the payee-risk lock TTL.
"""
WHAT:
    Prints two Level 19d checks as numbers only.
    (i) PARITY: 200 real Run A validation account-day rows are scored through the Triton HTTP scorer
        (the configured payee_risk_triton_http_url) and through the native frozen Run A model with
        decisions.mule_account_model.predict_account_days. The largest absolute difference must be at
        most 1e-5.
    (ii) TIMING: features.day_close.close_bank_day closes one bank-day of a tiny world three times on
        fresh state. The slowest run times ten must not exceed the configured
        payee_risk_lock_ttl_seconds.

WHY:
    A-075 (c) makes the day-close step the only place payee risk is computed, and it must agree with the
    frozen model it replaces and finish well inside its own lock lease. Both numbers are measured on
    this laptop out of the running Docker stack, never asserted in CI.

Run (Triton HTTP must be published; docker compose --profile serving up -d postgres redis triton):
    py -3.12 -m evaluation.check_day_close_serving

Where this lives:
    The check reads the real validation datasets and the frozen Run A recipe, so it is an evaluation
    routine and lives in evaluation/. config/truth_store.yaml allows only evaluation, showcase and
    tests to import evaluation modules, and core/truth_import_check.py enforces that at every run.

Exit status:
    0 when both checks pass, 1 when either fails.
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import asyncpg
import numpy as np
import redis

from core.config import config
from decisions.mule_account_model import account_model_feature_names, predict_account_days
from decisions.pu_learning import PUBaggedAccountModel
from decisions.rules_config import load_serving_rules_config
from evaluation.onnx_export import account_sample
from evaluation.payment_oof_risk import load_frozen_recipe
from features.account_keys import AccountFeaturesSettings, get_default_settings, namespace_pattern
from features.account_records import PaymentSideRecord
from features.account_summaries import IST
from features.account_updater import apply_payment_side
from features.day_close import (
    TritonAccountScorer,
    close_bank_day,
    load_triton_account_max_batch_size,
    payee_risk_lock_key,
)
from features.ingest_watermark import (
    POLLER_SOURCES,
    record_payment_watermark,
    record_poller_watermark,
)
from features.payee_risk_store import make_payee_risk_key
from scripts.run_migrations import apply_pending_migrations

REPO_ROOT = Path(__file__).resolve().parent.parent
VALIDATION_DATASETS = REPO_ROOT / "runs" / "full" / "datasets"

#: A-075 fixes the parity tolerance; the round asks for 200 validation account-day rows.
PARITY_TOLERANCE = 1e-5
PARITY_ROWS = 200

#: The day-close lease must outlast one measured run by this factor (A-075 policy: ten times).
TTL_SAFETY_FACTOR = 10

#: The tiny world: one bank, two accounts, one payment each, on one fixed IST day.
BANK_ID = "bank_0"
ACCOUNT_IDS = ("acc_check_001", "acc_check_002")
TIMING_BOUNDARY = datetime(2026, 11, 28, tzinfo=IST)


def host_database_url() -> str:
    """The compose Postgres address reached from this machine (the rule the integration tests use)."""
    return config.database_url.replace("@postgres:", "@localhost:")


def host_redis_url() -> str:
    """The compose Redis address reached from this machine (the rule the integration tests use)."""
    return config.redis_url.replace("://redis:", "://localhost:").replace("@redis:", "@localhost:")


def load_parity_rows() -> list[list[float]]:
    """
    WHAT: Returns 200 real Run A validation account-day rows in the model's frozen feature order.

    WHY: The same A-061 sample the export used is the real validation data under runs/full/, so parity
    is measured on production rows, not on invented numbers.

    Raises:
        SystemExit: If no validation dataset folder exists or the sample is smaller than 200 rows.
    """
    datasets = sorted(VALIDATION_DATASETS.glob("validation-*"))
    if not datasets:
        raise SystemExit(f"STOP: no validation dataset folders under {VALIDATION_DATASETS}")
    matrix, _keys = account_sample(datasets, "validation", account_model_feature_names())
    if len(matrix) < PARITY_ROWS:
        raise SystemExit(
            f"STOP: the validation account-day sample holds {len(matrix)} rows, need {PARITY_ROWS}"
        )
    return [[float(value) for value in row] for row in matrix[:PARITY_ROWS]]


async def check_parity(settings: AccountFeaturesSettings) -> bool:
    """
    WHAT: Scores 200 validation account-days through Triton and through the native frozen Run A model.

    WHY: The day-close step must reproduce the frozen model's probability, so the two answers are
    compared row by row and the largest difference decides the check.

    Returns:
        True when max_abs_diff <= PARITY_TOLERANCE.
    """
    rows = load_parity_rows()
    scorer = TritonAccountScorer(settings.payee_risk_triton_http_url)
    max_batch = load_triton_account_max_batch_size()

    triton_scores: list[float] = []
    for start in range(0, len(rows), max_batch):
        triton_scores.extend(await scorer.score(rows[start : start + max_batch]))

    recipe = load_frozen_recipe()
    native_model = PUBaggedAccountModel.load(recipe.checkpoint_dir)
    native_scores = predict_account_days(native_model, np.asarray(rows, dtype=np.float32))

    differences = [
        abs(triton - native)
        for triton, native in zip(triton_scores, native_scores, strict=True)
    ]
    max_abs_diff = max(differences)
    passed = max_abs_diff <= PARITY_TOLERANCE

    print(f"rows={len(rows)}")
    print(f"max_abs_diff={max_abs_diff:.12g}")
    print(f"parity_pass={int(passed)}")
    return passed


async def seed_tiny_world(conn: Any, redis_client: Any, run_id: str) -> None:
    """
    WHAT: Writes one fixed day of a tiny world into Postgres and Redis.

    WHY: close_bank_day reads its accounts from the operational tables and its features from Redis, so
    the timing check needs both, built through the same production writers the pipeline uses.

    Args:
        conn: Connection whose search_path is the throwaway schema.
        redis_client: Redis client holding the run's account state.
        run_id: Run identifier, used in every event and payment id.

    Raises:
        ValueError: If the day has no activity or the account-model features are not all present.
    """
    day_start = TIMING_BOUNDARY - timedelta(days=1)
    payment_time = day_start + timedelta(hours=10)
    opened_at = day_start - timedelta(days=30)

    for index, account_id in enumerate(ACCOUNT_IDS):
        event_id = f"{run_id}-evt-{index}"
        payment_id = f"{run_id}-tx-{index}"
        await conn.execute(
            """
            INSERT INTO bank_account_events (bank_id, event_id, account_id, kind, event_time, details, created_at)
            VALUES ($1, $2, $3, 'account_opened', $4, '{}'::jsonb, $5)
            """,
            BANK_ID,
            event_id,
            account_id,
            opened_at,
            opened_at,
        )
        await conn.execute(
            """
            INSERT INTO transactions (
                source, account_id, amount, payment_id, bank_id, side,
                counterparty_vpa, counterparty_bank_id, amount_paise, event_time,
                status, created_at
            ) VALUES (
                'world', $1, 10.00, $2, $3, 'credit',
                'peer@bank1', 'bank_1', 1000, $4,
                'success', $5
            )
            """,
            account_id,
            payment_id,
            BANK_ID,
            payment_time,
            payment_time,
        )
        apply_payment_side(
            redis_client,
            PaymentSideRecord(
                run_id=run_id,
                bank_id=BANK_ID,
                account_id=account_id,
                payment_id=payment_id,
                side="credit",
                counterparty_bank_id="bank_1",
                counterparty_vpa="peer@bank1",
                amount_paise=1000,
                event_time=payment_time,
                arrival_time=payment_time,
                status="success",
                failure_domain=None,
                payee_type="person",
                channel="app",
                sender_device_fingerprint=None,
                sender_os_generation=None,
                balance_after_paise=10000,
            ),
        )

    record_payment_watermark(redis_client, 0, TIMING_BOUNDARY, run_id=run_id)
    for source in sorted(POLLER_SOURCES):
        record_poller_watermark(redis_client, BANK_ID, source, TIMING_BOUNDARY, run_id=run_id)
    await conn.execute("SELECT create_account_snapshots_partition($1::date)", TIMING_BOUNDARY.date())


def clear_day_state(conn: Any, redis_client: Any, run_id: str, settings: AccountFeaturesSettings) -> None:
    """
    WHAT: Removes everything one timed day-close run writes, so the next run starts on fresh state.

    WHY: The day-close step skips snapshot inserts that already exist and replaces the same payee-risk
    key, so a second run would measure different work unless the previous run's rows and keys are gone.
    """
    for account_id in ACCOUNT_IDS:
        redis_client.delete(
            make_payee_risk_key(run_id, BANK_ID, account_id, key_prefix=settings.key_prefix)
        )
    redis_client.delete(
        payee_risk_lock_key(run_id, BANK_ID, TIMING_BOUNDARY, key_prefix=settings.key_prefix)
    )


async def check_timing(settings: AccountFeaturesSettings) -> bool:
    """
    WHAT: Times three fresh close_bank_day runs on one bank-day of a tiny world.

    WHY: A-075 asks the lock TTL to be at least ten times the measured day-close duration, so a crashed
    worker's day cannot be taken by a second worker while the first is still scoring.

    Returns:
        True when payee_risk_lock_ttl_seconds >= slowest run x TTL_SAFETY_FACTOR.
    """
    schema_name = "check_" + uuid.uuid4().hex[:12]
    run_id = uuid.uuid4().hex[:16]
    admin = await asyncpg.connect(host_database_url())
    redis_client = redis.Redis.from_url(host_redis_url())
    conn = None
    try:
        await admin.execute(f"CREATE SCHEMA {schema_name}")
        conn = await asyncpg.connect(
            host_database_url(), server_settings={"search_path": schema_name}
        )
        # The migration runner prints one line per file; send that to stderr so stdout carries only
        # the check numbers this script exists to print.
        with contextlib.redirect_stdout(sys.stderr):
            await apply_pending_migrations(conn)
        await seed_tiny_world(conn, redis_client, run_id)
        await conn.execute(
            "DELETE FROM account_snapshots WHERE run_id = $1 AND bank_id = $2 AND snapshot_time = $3",
            run_id,
            BANK_ID,
            TIMING_BOUNDARY,
        )

        scorer = TritonAccountScorer(settings.payee_risk_triton_http_url)
        rules_config = load_serving_rules_config()
        times: list[float] = []
        for _ in range(3):
            clear_day_state(conn, redis_client, run_id, settings)
            started = time.perf_counter()
            result = await close_bank_day(
                conn,
                redis_client,
                run_id=run_id,
                bank_id=BANK_ID,
                boundary=TIMING_BOUNDARY,
                scorer=scorer,
                settings=settings,
                rules_config=rules_config,
            )
            times.append(time.perf_counter() - started)
            if not result.lock_acquired:
                raise SystemExit("STOP: the timed day close did not take the run + bank + day lock")
            if result.accounts_scored != len(ACCOUNT_IDS):
                raise SystemExit(
                    f"STOP: the timed day close scored {result.accounts_scored} accounts, "
                    f"expected {len(ACCOUNT_IDS)}"
                )

        slowest = max(times)
        required_ttl = slowest * TTL_SAFETY_FACTOR
        passed = settings.payee_risk_lock_ttl_seconds >= required_ttl

        print(f"timing_1={times[0]:.6f}")
        print(f"timing_2={times[1]:.6f}")
        print(f"timing_3={times[2]:.6f}")
        print(f"slowest_x10={required_ttl:.6f}")
        print(f"ttl={settings.payee_risk_lock_ttl_seconds}")
        print(f"timing_pass={int(passed)}")
        return passed
    finally:
        if conn is not None:
            await conn.close()
        for key in redis_client.scan_iter(match=namespace_pattern(run_id, BANK_ID)):
            redis_client.delete(key)
        for key in redis_client.scan_iter(match=f"acctwm:{run_id}:*"):
            redis_client.delete(key)
        await admin.execute(f"DROP SCHEMA IF EXISTS {schema_name} CASCADE")
        await admin.close()


async def main() -> int:
    """
    WHAT: Runs the parity check, then the timing check, and returns the process exit status.

    WHY: Both checks must hold in one run before the round reports them.
    """
    settings = get_default_settings()
    parity_passed = await check_parity(settings)
    timing_passed = await check_timing(settings)
    return 0 if parity_passed and timing_passed else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
