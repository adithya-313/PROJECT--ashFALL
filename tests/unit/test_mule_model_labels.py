"""
WHAT: Unit tests for the Level 18a4 label-cut switch: the config default, the exact arrival-time cut,
its strict boundary, and refusal of unknown cuts or malformed config files.

WHY: A training row taken after the bank learned about an account leaks the label, so the builder
must cut at the label's exact arrival time by default and must never silently accept an unknown cut.
"""

from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from decisions.mule_account_model import (
    build_training_rows,
    load_mule_model_config,
)
from tests.unit.mule_model_config_fixture import write_mule_model_config

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "config" / "mule_model.yaml"


def _snapshot(account_id: str, moment: datetime, value: float) -> dict[str, object]:
    """Builds one daily snapshot row for the given account and moment."""
    return {
        "world_id": "world-0",
        "bank_id": "bank_0",
        "account_id": account_id,
        "snapshot_time": moment,
        "snapshot_kind": "daily",
        "distinct_payers_24h": value,
        "account_age_days": moment.day,
    }


def _label(account_id: str, moment: datetime, verdict: str = "fraud") -> dict[str, object]:
    """Builds one bank-visible label row, a fraud label unless told otherwise, arriving at the given moment."""
    return {
        "world_id": "world-0",
        "account_id": account_id,
        "source": "complaint",
        "verdict": verdict,
        "arrival_time": moment,
    }


def _committed_maturity_days() -> int | None:
    """Reads the committed window straight from the config file, without the loader."""
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return raw["parameters"]["label_maturity_days"]["value"]


def test_config_default_cut_is_arrival_time() -> None:
    """The committed config selects the exact arrival-time cut and carries the committed window."""
    assert load_mule_model_config().label_cut == "arrival_time"
    assert load_mule_model_config(CONFIG_PATH).label_cut == "arrival_time"
    assert load_mule_model_config().label_maturity_days == _committed_maturity_days()


def test_default_cut_drops_label_day_snapshot_after_arrival() -> None:
    """Without an explicit cut the builder uses the config and drops the snapshot after arrival."""
    snapshots = [
        _snapshot("acc_labelled", datetime(2026, 9, 1, 12, 0, tzinfo=timezone.utc), 1.0),
        _snapshot("acc_labelled", datetime(2026, 9, 2, 12, 0, tzinfo=timezone.utc), 2.0),
    ]
    labels = [_label("acc_labelled", datetime(2026, 9, 2, 10, 0, tzinfo=timezone.utc))]

    matrix, targets, row_keys = build_training_rows(snapshots, labels, label_maturity_days=0)

    assert len(matrix) == 1
    assert targets == [1]
    assert row_keys[0][3].isoformat() == "2026-09-01"


def test_snapshot_exactly_at_arrival_time_is_dropped() -> None:
    """A snapshot at the same instant as the first label is not a row the bank held before it."""
    snapshots = [
        _snapshot("acc_labelled", datetime(2026, 9, 1, 12, 0, tzinfo=timezone.utc), 1.0),
        _snapshot("acc_labelled", datetime(2026, 9, 2, 10, 0, tzinfo=timezone.utc), 2.0),
    ]
    labels = [_label("acc_labelled", datetime(2026, 9, 2, 10, 0, tzinfo=timezone.utc))]

    matrix, targets, row_keys = build_training_rows(snapshots, labels, label_cut="arrival_time", label_maturity_days=0)

    assert len(matrix) == 1
    assert targets == [1]
    assert [key[3].isoformat() for key in row_keys] == ["2026-09-01"]


def test_an_account_the_bank_only_cleared_stays_negative_and_keeps_every_day() -> None:
    """A not_fraud label must not teach the model that an innocent account is a mule, nor drop its days."""
    snapshots = [
        _snapshot("acc_cleared", datetime(2026, 9, day, 12, 0, tzinfo=timezone.utc), float(day)) for day in (1, 2, 3)
    ]
    labels = [_label("acc_cleared", datetime(2026, 9, 2, 10, 0, tzinfo=timezone.utc), "not_fraud")]

    _, targets, row_keys = build_training_rows(snapshots, labels, label_maturity_days=0)

    assert targets == [0, 0, 0]
    assert [key[3].day for key in row_keys] == [1, 2, 3]


def test_both_verdicts_make_a_positive_cut_at_the_first_fraud_label() -> None:
    """Cleared on day 2 and reported as fraud on day 4: days 1 to 3 are positive rows, later days are dropped."""
    snapshots = [
        _snapshot("acc_both", datetime(2026, 9, day, 12, 0, tzinfo=timezone.utc), float(day)) for day in (1, 2, 3, 4, 5)
    ]
    labels = [
        _label("acc_both", datetime(2026, 9, 2, 10, 0, tzinfo=timezone.utc), "not_fraud"),
        _label("acc_both", datetime(2026, 9, 4, 10, 0, tzinfo=timezone.utc), "fraud"),
    ]

    _, targets, row_keys = build_training_rows(snapshots, labels, label_maturity_days=0)

    assert targets == [1, 1, 1]
    assert [key[3].day for key in row_keys] == [1, 2, 3]


def test_an_unknown_verdict_is_refused() -> None:
    """A verdict outside the two allowed words is an error, never silently one or the other."""
    labels = [_label("acc", datetime(2026, 9, 2, 10, 0, tzinfo=timezone.utc), "maybe")]
    with pytest.raises(ValueError, match="label verdict must be one of"):
        build_training_rows([], labels, label_maturity_days=0)


def test_unknown_label_cut_is_refused() -> None:
    """An unrecognised cut is an error, never a silent default."""
    with pytest.raises(ValueError, match="label_cut must be one of"):
        build_training_rows([], [], label_cut="yesterday")


def test_maturity_drops_each_worlds_own_trailing_days() -> None:
    """The maturity window is applied against each world's last day, never a global one."""
    snapshots: list[dict[str, object]] = []
    for snapshot_day in range(1, 11):
        snapshots.append(
            _snapshot("acc_long", datetime(2026, 9, snapshot_day, 12, 0, tzinfo=timezone.utc), float(snapshot_day))
        )
    for snapshot_day in range(1, 6):
        row = _snapshot("acc_short", datetime(2026, 9, snapshot_day, 12, 0, tzinfo=timezone.utc), float(snapshot_day))
        row["world_id"] = "world-1"
        snapshots.append(row)

    _, _, row_keys = build_training_rows(snapshots, [], label_maturity_days=2)

    kept: dict[str, list[str]] = {}
    for world_id, _, _, day in row_keys:
        kept.setdefault(world_id, []).append(day.isoformat())
    assert kept == {
        "world-0": [f"2026-09-{day:02d}" for day in range(1, 9)],
        "world-1": ["2026-09-01", "2026-09-02", "2026-09-03"],
    }


def test_negative_label_maturity_is_refused() -> None:
    """A negative maturity window is an error, never a silent no-op."""
    with pytest.raises(ValueError, match="label_maturity_days must be a non-negative integer"):
        build_training_rows([], [], label_maturity_days=-1)


def test_config_loader_refuses_unknown_value(tmp_path: Path) -> None:
    """A config whose label_cut is not an allowed cut is refused."""
    config_path = tmp_path / "mule_model.yaml"
    write_mule_model_config(config_path, label_cut="next_week")

    with pytest.raises(ValueError, match="label_cut .* must be one of"):
        load_mule_model_config(config_path)


def test_config_loader_refuses_missing_file(tmp_path: Path) -> None:
    """A missing config file is an error, never an empty default."""
    with pytest.raises(FileNotFoundError, match="Mule model configuration not found"):
        load_mule_model_config(tmp_path / "absent.yaml")
