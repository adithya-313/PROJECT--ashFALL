"""Tests for the live stack's start-up diagnostics: the down-service error and the kept pipeline log.

Docker is faked: running_services, the build steps and the tear-down are replaced, so only the real start() runs.
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import pytest

from showcase import level_19_live as live


def _fake_docker(monkeypatch: pytest.MonkeyPatch, running: set[str]) -> list[Path]:
    """Fakes the running services and the tear-down; returns the temp folders the tear-down removed."""
    removed: list[Path] = []

    def stop_sync(stack: live.LiveStack) -> None:
        """Removes the temp folder once, as the real tear-down does (atexit calls it again), and remembers it."""
        if stack.stopped:
            return
        stack.stopped = True
        shutil.rmtree(stack.temp_dir)
        removed.append(stack.temp_dir)

    monkeypatch.setattr(live, "running_services", lambda: set(running))
    monkeypatch.setattr(live.LiveStack, "stop_sync", stop_sync)
    return removed


def test_a_down_service_is_named_and_nothing_is_built(monkeypatch: pytest.MonkeyPatch) -> None:
    """With nationalsim down, start() raises the named error before any temp folder or build step."""
    _fake_docker(monkeypatch, set(live.SERVICES_THAT_MUST_RUN) - {"nationalsim"})

    def no_temp_folder(prefix: str) -> str:
        """Fails the test if start() gets as far as building."""
        raise AssertionError("start() began building with a service down")

    monkeypatch.setattr(live.tempfile, "mkdtemp", no_temp_folder)

    with pytest.raises(RuntimeError) as caught:
        asyncio.run(live.LiveStack.start("0" * 16))

    assert str(caught.value) == "nationalsim is not running — start it with docker compose up -d nationalsim"


@pytest.mark.parametrize(
    ("raised", "expected_type"),
    [(live.PipelineStoppedEarly, live.PipelineStoppedEarly), (ValueError, RuntimeError)],
)
def test_a_failed_start_keeps_the_pipeline_log(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    raised: type[Exception],
    expected_type: type[Exception],
) -> None:
    """The log is copied before the temp folder goes, and the error message carries the copy's path."""
    removed = _fake_docker(monkeypatch, set(live.SERVICES_THAT_MUST_RUN))
    monkeypatch.setattr(live, "REPORTS_DIR", tmp_path)

    async def failing_build(stack: live.LiveStack) -> None:
        """Writes a pipeline log, then fails the start."""
        stack.pipeline_log = stack.temp_dir / "pipeline.log"
        stack.pipeline_log.write_bytes(b"connection reset by peer\n")
        raise raised("boom")

    monkeypatch.setattr(live.LiveStack, "_build", failing_build)

    with pytest.raises(expected_type) as caught:
        asyncio.run(live.LiveStack.start("0" * 16))

    copies = list((tmp_path / "live_stack" / "evidence").glob("pipeline_failed_*.log"))
    assert len(copies) == 1
    assert copies[0].read_bytes() == b"connection reset by peer\n"
    assert str(copies[0]) in str(caught.value)
    assert "boom" in str(caught.value)
    assert len(removed) == 1 and not removed[0].exists()


def test_the_evidence_folder_follows_the_showcase_that_is_running(monkeypatch: pytest.MonkeyPatch) -> None:
    """A call from level 21's part u module lands in that level's part folder."""
    monkeypatch.setattr(live.sys, "argv", ["showcase", "--level", "21", "--part", "u"])
    module_globals: dict[str, object] = {"__name__": "showcase.level_21_u", "evidence_folder": live.evidence_folder}

    exec("found = evidence_folder()", module_globals)

    assert module_globals["found"] == live.REPORTS_DIR / "level_21" / "part_u" / "evidence"
