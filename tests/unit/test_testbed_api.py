"""Unit tests for the read-only Testbed API.

WHAT: Exercises evaluation/testbed_api/app.py with FastAPI's TestClient against
a temporary reports folder, so no real showcase report is touched.

WHY: The showcase board must show exactly what the showcase writer stored, and
must never turn a missing or broken report into a pass.

TERM: result.json: the per-level report written by showcase/reporting.py, with
a "stable" section and a "run_info" section.
"""

from pathlib import Path

from fastapi.testclient import TestClient

from evaluation.testbed_api import app as testbed_app
from world.run_identity import REPO_ROOT

CLIENT = TestClient(testbed_app.app)

# A complete stored result, used as the exact expected answer.
STORED_RESULT = {
    "stable": {
        "level_number": 7,
        "title": "Transactional Integrity",
        "mode": "quick",
        "overall_status": "PASSED",
        "checks": [
            {"name": "Events reach Kafka", "kind": "integration", "status": "PASS", "key_number": "3"},
            {"name": "Events survive a restart", "kind": "integration", "status": "PASS", "key_number": "2"},
        ],
    },
    "run_info": {
        "finished_at": "2026-12-01T10:11:12+00:00",
        "total_seconds": 12.5,
        "code_version": "abc1234",
        "check_seconds": {"Events reach Kafka": 1.0, "Events survive a restart": 1.1},
    },
}


def write_result(reports_dir: Path, level: int, content: str | dict) -> None:
    """Write result.json for one level under a temporary reports folder."""
    level_dir = reports_dir / f"level_{level:02d}"
    level_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(content, str):
        (level_dir / "result.json").write_text(content, encoding="utf-8")
    else:
        import orjson

        (level_dir / "result.json").write_bytes(orjson.dumps(content))


def test_existing_result_is_returned_exactly_as_stored(tmp_path: Path, monkeypatch) -> None:
    """A level with result.json returns the stored status, run details and checks unchanged."""
    monkeypatch.setattr(testbed_app, "REPORTS_DIR", tmp_path)
    write_result(tmp_path, 7, STORED_RESULT)

    response = CLIENT.get("/testbed/showcase/7")

    assert response.status_code == 200
    assert response.json() == {
        "level": 7,
        "status": "PASSED",
        "finished_at": "2026-12-01T10:11:12+00:00",
        "code_version": "abc1234",
        "checks": STORED_RESULT["stable"]["checks"],
    }


def test_missing_result_is_not_run_yet(tmp_path: Path, monkeypatch) -> None:
    """A built level whose report has not been written yet says "not_run_yet"."""
    monkeypatch.setattr(testbed_app, "REPORTS_DIR", tmp_path)

    response = CLIENT.get("/testbed/showcase/8")

    assert response.status_code == 200
    assert response.json() == {"level": 8, "status": "not_run_yet"}


def test_malformed_result_is_unreadable_and_never_passed(tmp_path: Path, monkeypatch) -> None:
    """A broken result.json is "unreadable", carries the parse error, and never says PASSED."""
    monkeypatch.setattr(testbed_app, "REPORTS_DIR", tmp_path)
    write_result(tmp_path, 9, "{not valid json")

    response = CLIENT.get("/testbed/showcase/9")

    assert response.status_code == 200
    body = response.json()
    assert body["level"] == 9
    assert body["status"] == "unreadable"
    assert body["error"]
    assert "PASSED" not in response.text


def test_bad_level_parameter_is_422_and_unknown_level_is_404(tmp_path: Path, monkeypatch) -> None:
    """A non-integer level is rejected by FastAPI, and an unbuilt level is a 404."""
    monkeypatch.setattr(testbed_app, "REPORTS_DIR", tmp_path)

    assert CLIENT.get("/testbed/showcase/abc").status_code == 422
    assert CLIENT.get("/testbed/showcase/999").status_code == 404


def test_list_contains_every_level_once_in_level_order(tmp_path: Path, monkeypatch) -> None:
    """The showcase list covers every built level, without duplicates, in ascending order."""
    monkeypatch.setattr(testbed_app, "REPORTS_DIR", tmp_path)
    expected = sorted(
        int(path.stem.split("_")[1])
        for path in (REPO_ROOT / "showcase").glob("level_??.py")
    )

    response = CLIENT.get("/testbed/showcase")

    assert response.status_code == 200
    levels = [row["level"] for row in response.json()["levels"]]
    assert levels == expected
    assert len(levels) == len(set(levels))
