# File: tests/unit/test_laptop_run.py
# Purpose: Level 24a: the laptop run publishes no secret, stops at the first failure, and never commits half a result.

import sys
from pathlib import Path
from typing import Any

import pytest

from scripts import laptop_run
from scripts.laptop_run import RunStopped, hide_secrets, probe_service, push_results, run_step


def test_no_value_of_the_env_files_reaches_the_report(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    lines = ["POSTGRES_USER=postgres", "DATABASE_URL=postgresql://postgres:in-the-url@postgres/x", 'BANK_KEY="quoted"']
    env_file.write_text("\n".join([*lines, "GRAFANA_PASSWORD=quoted-longer", "EMPTY_SECRET="]), encoding="utf-8")
    text = "postgres answered; postgresql://postgres:in-the-url@127.0.0.1 quoted quoted-longer"
    hidden = hide_secrets(text, [env_file, tmp_path / "missing"])
    assert hidden == "postgres answered; postgresql://postgres:***@127.0.0.1 *** ***"


def test_a_failed_step_stops_the_run_with_its_last_lines() -> None:
    report: list[str] = []
    with pytest.raises(RunStopped, match="the reason"):
        run_step("step", [sys.executable, "-c", "print('the reason'); raise SystemExit(3)"], {}, report)
    assert report[0].startswith("step: FAILED with exit code 3")


@pytest.mark.anyio
async def test_one_missing_answer_makes_a_service_unreliable() -> None:
    calls = []

    async def fails_once(host: str) -> None:
        calls.append(host)
        if len(calls) == 4:
            raise ConnectionError

    healthy, line = await probe_service("redis", fails_once, "localhost")
    assert not healthy
    assert "9/10 answered" in line and "ConnectionError" in line
    assert (await probe_service("redis", fails_once, "localhost"))[0]


@pytest.mark.parametrize("finished", [True, False])
def test_results_are_committed_only_after_a_complete_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, finished: bool
) -> None:
    commands: list[tuple[Any, ...]] = []
    monkeypatch.setattr(laptop_run, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(laptop_run, "REPORT_PATH", tmp_path / "reports" / "run.txt")
    monkeypatch.setattr(laptop_run, "git", lambda *arguments: commands.append(arguments) or "")
    push_results(["a line"], finished)

    added = set(commands[0][2:])
    assert added == (set(laptop_run.RESULT_FILES) if finished else set())
    assert [command[0] for command in commands] == ["add", "commit", "push"]
    assert (tmp_path / "reports" / "run.txt").read_text(encoding="utf-8") == "a line\n"


@pytest.mark.anyio
async def test_a_service_that_is_still_loading_is_waited_for() -> None:
    answers = iter([ConnectionError(), None])

    async def loading(_host: str) -> None:
        answer = next(answers)
        if answer is not None:
            raise answer

    await laptop_run.wait_for_first_answer(loading, "localhost")
    assert next(answers, "both used") == "both used"
