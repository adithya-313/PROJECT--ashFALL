# File: tests/unit/test_level_23_u_evidence.py
# Purpose: The quick mode of the Level 23 screen showcase trusts a committed record. These tests prove when it must
#          refuse that record.
"""Checks read_evidence() and short_rupees() of showcase/level_23_u.py."""

from pathlib import Path

import orjson
import pytest

from showcase import level_23_u as u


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
            "23u-1": {"status": "PASS", "key_number": "7 seen", "numbers": {"seen": 7}},
            "23u-2": {"status": "FAIL", "key_number": "-", "numbers": {}},
        },
        "inputs_sha256": inputs,
    }
    (folder / "evidence.json").write_bytes(orjson.dumps(record))


def test_a_matching_record_is_read_back_with_its_date(evidence: Path) -> None:
    """The recorded number is shown together with the day it was measured."""
    outcome = u.read_evidence("23u-1")
    assert outcome.key_number == "recorded 2026-12-24: 7 seen"
    assert outcome.evidence == {"seen": 7}


def test_a_changed_covered_file_is_refused_by_name(evidence: Path) -> None:
    """Evidence says nothing about code that changed afterwards."""
    (evidence / "ui/src/trace/TraceGraph.tsx").write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ui/src/trace/TraceGraph.tsx"):
        u.read_evidence("23u-1")


def test_a_covered_file_the_record_left_out_is_refused(evidence: Path) -> None:
    """Skipping a file in the record must not make the record easier to pass."""
    left_out = u.COVERED_FILES[0]
    write_record(evidence, {name: u.file_sha256(evidence / name) for name in u.COVERED_FILES if name != left_out})
    with pytest.raises(ValueError, match=left_out):
        u.read_evidence("23u-1")


@pytest.mark.parametrize("check_id", ["23u-2", "23u-9"])
def test_a_failed_or_unknown_check_is_refused(evidence: Path, check_id: str) -> None:
    """Only a recorded pass counts."""
    with pytest.raises(ValueError, match=check_id):
        u.read_evidence(check_id)


def test_missing_evidence_is_refused(evidence: Path) -> None:
    """No record is a failure, not a pass."""
    (evidence / "evidence.json").unlink()
    with pytest.raises(ValueError, match="is missing"):
        u.read_evidence("23u-1")


def test_the_picture_writes_paise_only_when_there_are_any() -> None:
    """The browser check compares arrows with this text, so it must follow shortRupees in ui/src/lib/trace.ts."""
    assert (u.short_rupees(2_300_000), u.short_rupees(2_403_846)) == ("₹23,000", "₹24,038.46")
