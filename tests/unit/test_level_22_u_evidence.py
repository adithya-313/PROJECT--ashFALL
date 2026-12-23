# File: tests/unit/test_level_22_u_evidence.py
# Purpose: The quick mode of the Level 22 screen showcase trusts a committed record. These tests prove when it must
#          refuse that record, and that rupees are written the way the UI writes them.
"""Checks read_evidence() and format_rupees() of showcase/level_22_u.py."""

from pathlib import Path

import orjson
import pytest

from showcase import level_22_u as u


@pytest.fixture
def evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository with every covered file and a matching record of one passed and one failed check."""
    for name in u.COVERED_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"content of {name}\n", encoding="utf-8")
    monkeypatch.setattr(u, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(u, "EVIDENCE_PATH", tmp_path / "evidence.json")
    write_record(tmp_path, {name: u.file_sha256(tmp_path / name) for name in u.COVERED_FILES})
    return tmp_path


def write_record(folder: Path, inputs: dict[str, str]) -> None:
    """Writes an evidence file with the given covered-file hashes."""
    record = {
        "recorded_at": "2026-12-24T02:00:00+00:00",
        "checks": {
            "22u-1": {"status": "PASS", "key_number": "7 seen", "numbers": {"seen": 7}},
            "22u-2": {"status": "FAIL", "key_number": "-", "numbers": {}},
        },
        "inputs_sha256": inputs,
    }
    (folder / "evidence.json").write_bytes(orjson.dumps(record))


def test_a_matching_record_is_read_back_with_its_date(evidence: Path) -> None:
    """The recorded number is shown together with the day it was measured."""
    outcome = u.read_evidence("22u-1")
    assert outcome.key_number == "recorded 2026-12-24: 7 seen"
    assert outcome.evidence == {"seen": 7}


def test_a_changed_covered_file_is_refused_by_name(evidence: Path) -> None:
    """Evidence says nothing about code that changed afterwards."""
    (evidence / "ui/src/pages/CasePage.tsx").write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ui/src/pages/CasePage.tsx"):
        u.read_evidence("22u-1")


def test_a_covered_file_the_record_left_out_is_refused(evidence: Path) -> None:
    """Skipping a file in the record must not make the record easier to pass."""
    left_out = u.COVERED_FILES[0]
    write_record(evidence, {name: u.file_sha256(evidence / name) for name in u.COVERED_FILES if name != left_out})
    with pytest.raises(ValueError, match=left_out):
        u.read_evidence("22u-1")


@pytest.mark.parametrize("check_id", ["22u-2", "22u-9"])
def test_a_failed_or_unknown_check_is_refused(evidence: Path, check_id: str) -> None:
    """Only a recorded pass counts."""
    with pytest.raises(ValueError, match=check_id):
        u.read_evidence(check_id)


def test_missing_evidence_is_refused(evidence: Path) -> None:
    """No record is a failure, not a pass."""
    (evidence / "evidence.json").unlink()
    with pytest.raises(ValueError, match="is missing"):
        u.read_evidence("22u-1")


def test_windows_line_ends_give_the_same_hash(tmp_path: Path) -> None:
    """Git on Windows may check the same file out with other line ends."""
    (tmp_path / "a").write_bytes(b"one\ntwo\n")
    (tmp_path / "b").write_bytes(b"one\r\ntwo\r\n")
    assert u.file_sha256(tmp_path / "a") == u.file_sha256(tmp_path / "b")


@pytest.mark.parametrize(
    ("paise", "text"),
    [(0, "₹0.00"), (5, "₹0.05"), (99_999, "₹999.99"), (100_000, "₹1,000.00"), (23_496_575, "₹2,34,965.75"),
     (1_234_567_890, "₹1,23,45,678.90")],
)
def test_rupees_use_indian_grouping(paise: int, text: str) -> None:
    """The same amounts the UI formatter writes."""
    assert u.format_rupees(paise) == text
