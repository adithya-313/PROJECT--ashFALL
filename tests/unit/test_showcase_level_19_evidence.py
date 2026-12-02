# File: tests/unit/test_showcase_level_19_evidence.py
# Purpose: Proves quick mode of the Level 19 showcase accepts a KNOWN LIMIT only for checks 19-4 and 19-5 with the
#          A-078 numbers, and rejects a KNOWN LIMIT anywhere else, a FAIL, and a limit without its numbers.

from pathlib import Path
from typing import Any

import orjson
import pytest

from showcase import level_19_checks as checks
from showcase.framework import KNOWN_LIMIT, PASS

BURST_COUNTS = {"8": {"model:None": 3}, "16": {"model:None": 2}, "32": {"rules:incomplete_request": 25}}


def limit_19_4() -> dict[str, Any]:
    """A KNOWN LIMIT record for 19-4 with its A-078 numbers."""
    return {
        "status": KNOWN_LIMIT, "key_number": "limit",
        "numbers": {
            "limit": "A-078", "bursts": BURST_COUNTS, "transport_errors_at_largest_burst": 7,
            "model_scored_after_burst": {"8": 10, "16": 10, "32": 9},
        },
    }


def limit_19_5() -> dict[str, Any]:
    """A KNOWN LIMIT record for 19-5 with its A-078 numbers."""
    return {
        "status": KNOWN_LIMIT, "key_number": "limit",
        "numbers": {
            "limit": "A-078", "live_holds": 0, "payee_risk_inputs": {"real": 8, "missing": 384},
            "preload": {"live_run_id": "a" * 16, "replay_run_id": "a" * 16},
            "scores": {"highest_raw": 0.0241, "hold_cut": 0.1304},
        },
    }


def passing() -> dict[str, Any]:
    """A PASS record."""
    return {"status": PASS, "key_number": "ok", "numbers": {}}


def write_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, records: dict[str, dict[str, Any]]) -> None:
    """Writes an evidence file with the given records and points the checks at it."""
    path = tmp_path / "laptop_evidence.json"
    path.write_bytes(orjson.dumps({"commit": "c" * 40, "inputs_sha256": {}, "checks": records}))
    monkeypatch.setattr(checks, "evidence_path", lambda: path)


def all_passing() -> dict[str, dict[str, Any]]:
    """Seven passing records."""
    return {check_id: passing() for check_id in checks.CHECK_IDS}


def test_quick_mode_accepts_the_two_documented_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """19-4 and 19-5 as KNOWN LIMIT with their numbers verify; the other checks stay PASS."""
    records = all_passing()
    records["19-4"], records["19-5"] = limit_19_4(), limit_19_5()
    write_evidence(tmp_path, monkeypatch, records)

    assert checks.verify_evidence("19-4").status == KNOWN_LIMIT
    assert checks.verify_evidence("19-5").status == KNOWN_LIMIT
    assert checks.verify_evidence("19-1").status == PASS


def test_quick_mode_rejects_a_known_limit_on_19_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A KNOWN LIMIT on any check other than 19-4 and 19-5 fails every verification."""
    records = all_passing()
    records["19-1"] = {"status": KNOWN_LIMIT, "key_number": "x", "numbers": {"limit": "A-078"}}
    write_evidence(tmp_path, monkeypatch, records)

    with pytest.raises(ValueError, match="KNOWN LIMIT is not allowed for check 19-1"):
        checks.verify_evidence("19-1")
    with pytest.raises(ValueError, match="19-1"):
        checks.verify_evidence("19-7")


def test_quick_mode_rejects_a_limit_without_its_numbers_and_any_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A KNOWN LIMIT without the A-078 numbers, and a recorded FAIL, are both rejected."""
    records = all_passing()
    records["19-4"] = {"status": KNOWN_LIMIT, "key_number": "x", "numbers": {}}
    write_evidence(tmp_path, monkeypatch, records)
    with pytest.raises(ValueError, match="A-078 marker"):
        checks.verify_evidence("19-4")

    records = all_passing()
    records["19-5"] = limit_19_5()
    records["19-3"] = {"status": "FAIL", "key_number": "x", "numbers": {}}
    write_evidence(tmp_path, monkeypatch, records)
    with pytest.raises(ValueError, match="19-3"):
        checks.verify_evidence("19-5")

    records = all_passing()
    limit = limit_19_5()
    limit["numbers"]["live_holds"] = 2
    records["19-5"] = limit
    write_evidence(tmp_path, monkeypatch, records)
    with pytest.raises(ValueError, match="zero holds"):
        checks.verify_evidence("19-5")
