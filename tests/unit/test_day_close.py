# File: tests/unit/test_day_close.py
# Purpose: Unit tests for the A-075 day-close step: batching, rules count, payee-risk keys and the lock.
"""Unit tests for features/day_close.py."""

import math
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import fakeredis
import pytest

import features.day_close as day_close
from features.account_snapshots import account_feature_names
from features.day_close import (
    account_score_matrix,
    build_payee_risk_scorer,
    close_bank_day,
    load_triton_account_max_batch_size,
    stored_snapshot_features,
)
from features.payee_risk_store import make_payee_risk_key, read_payee_risk

RUN_ID = "66db9aa439b092ee"
BANK_ID = "bank_0"
BOUNDARY = datetime(2026, 11, 28, 18, 30, tzinfo=timezone.utc)
RULES = SimpleNamespace(name="fake-serving-rules")


class FakePg:
    """Minimal connection: records the snapshot query and returns the rows the test prepared."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.fetch_calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append((query, args))
        return self.rows


class FakeScorer:
    """Returns a fixed score per row and records the size of every batch it was given."""

    def __init__(self, score: float = 0.42) -> None:
        self.score_value = score
        self.batch_sizes: list[int] = []

    async def score(self, rows: list[list[float]]) -> list[float]:
        self.batch_sizes.append(len(rows))
        return [self.score_value for _ in rows]


class RaisingScorer:
    """Stands in for a Triton failure."""

    async def score(self, rows: list[list[float]]) -> list[float]:
        raise RuntimeError("Triton is down")


def _feature_values(value: float = 1.0) -> list[float]:
    """One stored snapshot row in account_feature_names() order."""
    return [value for _ in account_feature_names()]


def _rows(account_ids: list[str]) -> list[dict[str, Any]]:
    """Snapshot rows as asyncpg would return them: account_id plus a JSON feature array."""
    return [
        {"account_id": account_id, "feature_values": _feature_values(0.5)}
        for account_id in account_ids
    ]


def _patch_snapshot_collaborators(monkeypatch: pytest.MonkeyPatch, account_ids: list[str]) -> None:
    """Replaces the selection and snapshot write with recorders, leaving day-close logic under test."""

    async def fake_select(pg: Any, run_id: str, bank_id: str, day_start: datetime, day_end: datetime) -> list[str]:
        return list(account_ids)

    async def fake_write(pg: Any, redis: Any, **kwargs: Any) -> int:
        return len(account_ids)

    monkeypatch.setattr(day_close, "select_daily_snapshot_accounts", fake_select)
    monkeypatch.setattr(day_close, "write_account_snapshots", fake_write)


def test_load_triton_account_max_batch_size_reads_the_model_config() -> None:
    """The batch limit comes from the served model's config.pbtxt, not a hardcoded number."""
    assert load_triton_account_max_batch_size() == 128


def test_load_triton_account_max_batch_size_custom_file_and_errors(tmp_path: Path) -> None:
    """A positive value is read; a missing file or a missing line is refused."""
    config = tmp_path / "config.pbtxt"
    config.write_text('name: "mule_account_xgb"\nmax_batch_size: 64\n', encoding="utf-8")
    assert load_triton_account_max_batch_size(config) == 64

    without_limit = tmp_path / "without_limit.pbtxt"
    without_limit.write_text('name: "mule_account_xgb"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="max_batch_size"):
        load_triton_account_max_batch_size(without_limit)

    with pytest.raises(FileNotFoundError):
        load_triton_account_max_batch_size(tmp_path / "absent.pbtxt")


def test_stored_snapshot_features_keeps_none_and_refuses_wrong_length() -> None:
    """A stored row is read by position, keeps a stored null as None, and must have the full length."""
    values = _feature_values(2.0)
    values[0] = None
    features = stored_snapshot_features(values)
    assert features[account_feature_names()[0]] is None
    assert features[account_feature_names()[1]] == 2.0

    with pytest.raises(ValueError, match="expected"):
        stored_snapshot_features(values[:-1])


def test_account_score_matrix_projects_snapshot_order_to_model_order() -> None:
    """Model inputs follow account_model_feature_names(), read from the stored names, not positions."""
    from decisions.mule_account_model import account_model_feature_names

    names = account_feature_names()
    features = {name: float(index) for index, name in enumerate(names)}
    matrix = account_score_matrix([features])

    expected = [float(names.index(name)) for name in account_model_feature_names()]
    assert matrix == [expected]


def test_account_score_matrix_turns_missing_values_into_nan_and_refuses_text() -> None:
    """A missing model feature stays missing (NaN) for XGBoost; a text value is refused."""
    from decisions.mule_account_model import account_model_feature_names

    model_names = account_model_feature_names()
    features = {name: 1.0 for name in account_feature_names()}
    features[model_names[0]] = None
    matrix = account_score_matrix([features])
    assert math.isnan(matrix[0][0])

    features[model_names[0]] = "not-a-number"
    with pytest.raises(ValueError, match="must be numeric"):
        account_score_matrix([features])


@pytest.mark.anyio
async def test_close_bank_day_writes_keys_with_rules_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each active account gets one payee-risk entry carrying its score and its rules-fired count."""
    _patch_snapshot_collaborators(monkeypatch, ["acc_a", "acc_b"])
    monkeypatch.setattr(day_close, "evaluate_rules", lambda features, config: SimpleNamespace(score=2))

    client = fakeredis.FakeRedis()
    pg = FakePg(_rows(["acc_a", "acc_b"]))
    result = await close_bank_day(
        pg,
        client,
        run_id=RUN_ID,
        bank_id=BANK_ID,
        boundary=BOUNDARY,
        scorer=FakeScorer(0.42),
        rules_config=RULES,
    )

    assert result.lock_acquired is True
    assert result.accounts_selected == 2
    assert result.accounts_scored == 2
    for account_id in ("acc_a", "acc_b"):
        score, rules_fired, reason = read_payee_risk(
            client,
            RUN_ID,
            BANK_ID,
            account_id,
            BOUNDARY.replace(hour=23, minute=59),
        )
        assert score == pytest.approx(0.42)
        assert rules_fired == 2
        assert reason is None
    assert client.get(day_close.payee_risk_lock_key(RUN_ID, BANK_ID, BOUNDARY)) is None


@pytest.mark.anyio
async def test_close_bank_day_batches_by_the_model_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Five accounts with a limit of two are scored as batches of 2, 2 and 1."""
    account_ids = ["acc_1", "acc_2", "acc_3", "acc_4", "acc_5"]
    _patch_snapshot_collaborators(monkeypatch, account_ids)
    monkeypatch.setattr(day_close, "evaluate_rules", lambda features, config: SimpleNamespace(score=0))
    monkeypatch.setattr(day_close, "load_triton_account_max_batch_size", lambda path=None: 2)

    scorer = FakeScorer(0.1)
    client = fakeredis.FakeRedis()
    result = await close_bank_day(
        FakePg(_rows(account_ids)),
        client,
        run_id=RUN_ID,
        bank_id=BANK_ID,
        boundary=BOUNDARY,
        scorer=scorer,
        rules_config=RULES,
    )

    assert scorer.batch_sizes == [2, 2, 1]
    assert result.accounts_scored == 5


@pytest.mark.anyio
async def test_close_bank_day_scorer_raising_writes_no_keys_and_releases_the_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Triton failure raises before any payee-risk key is written and leaves the day retryable."""
    _patch_snapshot_collaborators(monkeypatch, ["acc_a"])
    client = fakeredis.FakeRedis()

    with pytest.raises(RuntimeError, match="Triton is down"):
        await close_bank_day(
            FakePg(_rows(["acc_a"])),
            client,
            run_id=RUN_ID,
            bank_id=BANK_ID,
            boundary=BOUNDARY,
            scorer=RaisingScorer(),
            rules_config=RULES,
        )

    key = make_payee_risk_key(RUN_ID, BANK_ID, "acc_a")
    assert client.get(key) is None
    assert client.get(day_close.payee_risk_lock_key(RUN_ID, BANK_ID, BOUNDARY)) is None


@pytest.mark.anyio
async def test_close_bank_day_lock_held_does_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """While another worker holds the run + bank + day lock, the step returns without touching data."""
    calls: list[str] = []

    async def fake_select(*args: Any, **kwargs: Any) -> list[str]:
        calls.append("select")
        return ["acc_a"]

    monkeypatch.setattr(day_close, "select_daily_snapshot_accounts", fake_select)

    client = fakeredis.FakeRedis()
    lock_key = day_close.payee_risk_lock_key(RUN_ID, BANK_ID, BOUNDARY)
    client.set(lock_key, "other-worker")

    result = await close_bank_day(
        FakePg(_rows(["acc_a"])),
        client,
        run_id=RUN_ID,
        bank_id=BANK_ID,
        boundary=BOUNDARY,
        scorer=FakeScorer(),
        rules_config=RULES,
    )

    assert result.lock_acquired is False
    assert result.accounts_scored == 0
    assert calls == []
    assert client.get(lock_key) == b"other-worker"


def test_live_pipeline_scorer_uses_the_configured_triton_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The live pipeline's scorer is pointed at the address read from account_features.yaml."""
    created: list[str] = []

    class RecordingScorer:
        def __init__(self, url: str) -> None:
            created.append(url)

    monkeypatch.setattr(day_close, "TritonAccountScorer", RecordingScorer)

    scorer = build_payee_risk_scorer()

    assert created == [day_close.get_default_settings().payee_risk_triton_http_url]
    assert isinstance(scorer, RecordingScorer)


@pytest.mark.anyio
@pytest.mark.parametrize("run_scoped", [True, False])
async def test_close_bank_day_passes_the_watermark_scope_to_the_snapshot_write(
    monkeypatch: pytest.MonkeyPatch, run_scoped: bool
) -> None:
    """A replay reads run-scoped watermarks; a live plant only ever writes the shared ones."""
    seen: list[bool] = []

    async def fake_select(pg: Any, run_id: str, bank_id: str, day_start: datetime, day_end: datetime) -> list[str]:
        return ["acc_1"]

    async def fake_write(pg: Any, redis: Any, **kwargs: Any) -> int:
        seen.append(kwargs["run_scoped_watermarks"])
        return 1

    monkeypatch.setattr(day_close, "select_daily_snapshot_accounts", fake_select)
    monkeypatch.setattr(day_close, "write_account_snapshots", fake_write)
    monkeypatch.setattr(day_close, "evaluate_rules", lambda features, rules: SimpleNamespace(score=0))

    await close_bank_day(
        FakePg(_rows(["acc_1"])),
        fakeredis.FakeRedis(),
        run_id=RUN_ID,
        bank_id=BANK_ID,
        boundary=BOUNDARY,
        scorer=FakeScorer(),
        rules_config=RULES,
        run_scoped_watermarks=run_scoped,
    )

    assert seen == [run_scoped]
