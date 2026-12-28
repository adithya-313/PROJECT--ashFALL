# File: tests/unit/test_laptop_run.py
# Purpose: Level 24a: the laptop run publishes no secret, stops at the first failure, and never commits half a result.

import sys
from pathlib import Path
from typing import Any

import pytest

from benchmarks import load_run
from scripts import laptop_run
from scripts.laptop_run import RunStopped, hide_secrets, probe_service, push_results, run_step
from showcase import level_24_checks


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


COMMANDS = {
    "first": (["-m", "a"], ["a.json"]),
    "second": (["-m", "b"], ["b.json", "b.svg"]),
    "third": (["-m", "c"], ["c.json"]),
}


@pytest.mark.parametrize(("passed", "files"), [([], set()), (["first", "second"], {"a.json", "b.json", "b.svg"})])
def test_only_the_results_of_passed_commands_are_pushed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, passed: list[str], files: set[str]
) -> None:
    commands: list[tuple[Any, ...]] = []
    monkeypatch.setattr(laptop_run, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(laptop_run, "REPORT_PATH", tmp_path / "reports" / "run.txt")
    monkeypatch.setattr(laptop_run, "COMMANDS", COMMANDS)
    monkeypatch.setattr(laptop_run, "git", lambda *arguments: commands.append(arguments) or "")
    push_results(["a line"], passed)

    assert commands[0][:3] == ("add", "-f", "reports/run.txt")
    assert set(commands[0][3:]) == files
    assert [command[0] for command in commands] == ["add", "commit", "push"]
    assert (tmp_path / "reports" / "run.txt").read_text(encoding="utf-8") == "a line\n"


def test_a_failed_command_does_not_stop_the_others(monkeypatch: pytest.MonkeyPatch) -> None:
    """The commands take an hour together. A failure in the first must not cost the results of the rest."""

    def run(name: str, *_: Any) -> None:
        if name == "second":
            raise RunStopped("second failed. Its last lines: ...")

    async def reliable(_report: list[str]) -> None:
        """The services answer."""

    monkeypatch.setattr(laptop_run, "run_step", lambda *_: None)
    monkeypatch.setattr(laptop_run, "describe_machine", lambda _: "")
    monkeypatch.setattr(laptop_run, "check_services", reliable)
    monkeypatch.setattr(laptop_run, "compare_model_server_addresses", reliable)
    monkeypatch.setattr(laptop_run, "run_with_attempts", run)
    report: list[str] = []
    assert laptop_run.do_the_work(report, COMMANDS) == ["first", "third"]
    assert any("second failed" in line for line in report)


@pytest.mark.anyio
async def test_a_service_that_is_still_loading_is_waited_for() -> None:
    answers = iter([ConnectionError(), None])

    async def loading(_host: str) -> None:
        answer = next(answers)
        if answer is not None:
            raise answer

    await laptop_run.wait_for_first_answer(loading, "localhost")
    assert next(answers, "both used") == "both used"


BROKEN_CONNECTION = "    why: Not scored. Look at: x.py. Error: TimeoutError: Timeout reading from socket"
WRONG_RESULT = "    why: The account was not scored. Look at: x.py. Error: ValueError: no lien was proposed"


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (BROKEN_CONNECTION, True),
        (WRONG_RESULT, False),
        (f"{BROKEN_CONNECTION}\n{WRONG_RESULT}", False),
        ("Traceback: something else", False),
        ("Traceback:\n  File x\nredis.exceptions.TimeoutError: Timeout reading from socket\n", True),
        ("Traceback:\n  File x\nRuntimeError: the API did not become ready after a ConnectionResetError\n", False),
    ],
)
def test_only_a_broken_connection_is_a_reason_to_try_again(output: str, expected: bool) -> None:
    assert laptop_run.broke_on_a_connection(output) is expected


@pytest.mark.parametrize(("reason", "attempts"), [(BROKEN_CONNECTION, laptop_run.ATTEMPTS), (WRONG_RESULT, 1)])
def test_every_attempt_is_reported_and_a_wrong_result_is_never_repeated(
    monkeypatch: pytest.MonkeyPatch, reason: str, attempts: int
) -> None:
    monkeypatch.setattr(laptop_run, "describe_machine", lambda environment: "machine")
    report: list[str] = []
    with pytest.raises(RunStopped):
        laptop_run.run_with_attempts(
            "part c", [sys.executable, "-c", f"print({reason!r}); raise SystemExit(1)"], {}, report
        )
    assert sum("FAILED with exit code 1" in line for line in report) == attempts


def test_every_file_that_the_load_run_writes_is_pushed() -> None:
    """A chart that stays on the laptop would leave the report pointing at a file nobody else has."""
    _, configurations, _ = load_run.load_plan()
    written = {f"reports/loadtest/level_24b_{name}.{kind}" for name in configurations for kind in ("json", "svg")}
    written.add(load_run.REPORT_PATH.relative_to(laptop_run.REPO_ROOT).as_posix())
    written.add(level_24_checks.EVIDENCE_PATH.relative_to(laptop_run.REPO_ROOT).as_posix())
    pushed = {file for _, files in laptop_run.COMMANDS.values() for file in files}
    assert written <= pushed
    unjudged = level_24_checks.UNJUDGED_PATH.relative_to(laptop_run.REPO_ROOT).as_posix()
    assert laptop_run.UNFINISHED["Level 24 part b"] == unjudged


@pytest.mark.parametrize(("changed", "refused"), [("result.json", False), ("so_far.json", False), ("code.py", True)])
def test_leftovers_of_an_earlier_run_do_not_block_but_changed_code_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str, refused: bool
) -> None:
    """A real repository, because the question is what git itself answers."""
    monkeypatch.setattr(laptop_run, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(laptop_run, "BRANCH", "work")
    monkeypatch.setattr(laptop_run, "COMMANDS", {"only": (["-m", "a"], ["result.json"])})
    monkeypatch.setattr(laptop_run, "UNFINISHED", {"only": "so_far.json"})
    laptop_run.git("init", "-b", "work")
    laptop_run.git("config", "user.name", laptop_run.OWNER)
    laptop_run.git("config", "user.email", "owner@example.org")
    for name in ("result.json", "so_far.json", "code.py"):
        (tmp_path / name).write_text("old", encoding="utf-8")
    laptop_run.git("add", ".")
    laptop_run.git("commit", "-m", "first")
    (tmp_path / changed).write_text("new", encoding="utf-8")

    if refused:
        with pytest.raises(RunStopped, match="code.py"):
            laptop_run.check_repository()
    else:
        laptop_run.check_repository()


class _Docker:
    """Ours, one of another project, one that Docker deletes as soon as it stops, and one that a test started."""

    LABELS = {
        "project-ashfall-redis-1": "project-ashfall|false|", "other-1": "landauer|false|", "test-db": "|true|",
        "brave_hopper": "|false|true",
    }

    def __init__(self) -> None:
        self.changes: list[tuple[str, ...]] = []

    def __call__(self, *arguments: str) -> str:
        if arguments[0] == "ps":
            return "\n".join(self.LABELS)
        if arguments[0] == "inspect":
            return self.LABELS[arguments[-1]]
        self.changes.append(arguments)
        return ""


@pytest.fixture
def fake_docker(monkeypatch: pytest.MonkeyPatch) -> _Docker:
    fake = _Docker()
    monkeypatch.setattr(laptop_run, "docker", fake)
    monkeypatch.setattr(laptop_run, "COMPOSE_PROJECT", "project-ashfall")
    return fake


def test_containers_of_other_projects_are_started_again_even_when_the_run_breaks(fake_docker: _Docker) -> None:
    """Ours stays, and so does the one that stopping would delete."""
    with pytest.raises(RunStopped, match="broken"), laptop_run.other_projects_stopped(True, [], []):
        assert fake_docker.changes == [("stop", "other-1")]
        raise RunStopped("broken")
    assert fake_docker.changes == [("stop", "other-1"), ("start", "other-1")]


def test_without_permission_no_foreign_container_is_touched(fake_docker: _Docker) -> None:
    with pytest.raises(RunStopped, match="other-1.*--stop-other-projects"):
        with laptop_run.other_projects_stopped(False, [], []):
            pytest.fail("the run must not start")
    assert fake_docker.changes == []


@pytest.mark.parametrize(("passed", "pushed"), [([], True), (["load in three configurations"], False)])
def test_the_unfinished_load_run_is_pushed_only_when_it_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, passed: list[str], pushed: bool
) -> None:
    commands: list[tuple[str, ...]] = []
    monkeypatch.setattr(laptop_run, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(laptop_run, "REPORT_PATH", tmp_path / "reports" / "run.txt")
    monkeypatch.setattr(laptop_run, "git", lambda *arguments: commands.append(arguments) or "")
    unfinished = laptop_run.UNFINISHED["load in three configurations"]
    assert tmp_path / unfinished == tmp_path / load_run.UNFINISHED_PATH.relative_to(load_run.REPO_ROOT)
    (tmp_path / unfinished).parent.mkdir(parents=True)
    (tmp_path / unfinished).write_text("{}", encoding="utf-8")
    push_results([], passed)
    assert (unfinished in commands[0]) is pushed


@pytest.mark.parametrize("labels", [{"db-1": "medoRa|false|"}, {"Medora-api": "|false|"}])
def test_a_project_to_keep_stays_on_and_is_named_in_the_report(fake_docker: _Docker, labels: dict[str, str]) -> None:
    """Its name may stand in the container or in the project, in capital or small letters."""
    fake_docker.LABELS = fake_docker.LABELS | labels
    report: list[str] = []
    with laptop_run.other_projects_stopped(True, ["medoRa"], report):
        assert fake_docker.changes == [("stop", "other-1")]
    assert report[0] == f"running beside the measurement: test-db, brave_hopper, {next(iter(labels))}"


@pytest.mark.parametrize(
    ("words", "expected"),
    [([], list(laptop_run.COMMANDS)), (["--only", "slow decisions"], ["slow decisions"])],
)
def test_a_search_for_a_cause_only_runs_when_it_is_named(
    monkeypatch: pytest.MonkeyPatch, fake_docker: _Docker, words: list[str], expected: list[str]
) -> None:
    ran: list[str] = []
    monkeypatch.setattr(laptop_run.sys, "argv", ["laptop_run.py", "--stop-other-projects", *words])
    monkeypatch.setattr(laptop_run, "check_repository", lambda: None)
    monkeypatch.setattr(laptop_run, "git", lambda *_: "")
    monkeypatch.setattr(laptop_run, "do_the_work", lambda _report, commands: ran.extend(commands) or list(commands))
    monkeypatch.setattr(laptop_run, "push_results", lambda *_: None)
    assert laptop_run.main() == 0
    assert ran == expected


def test_a_failed_speed_check_is_searched_for_its_cause_at_once(
    monkeypatch: pytest.MonkeyPatch, fake_docker: _Docker
) -> None:
    """The run still counts as failed: finding a cause is not passing."""
    ran: list[str] = []
    pushed: list[list[str]] = []

    def work(_report: list[str], commands: dict[str, Any]) -> list[str]:
        ran.extend(commands)
        return [name for name in commands if name != laptop_run.SPEED_CHECK]

    monkeypatch.setattr(laptop_run.sys, "argv", ["laptop_run.py", "--stop-other-projects"])
    monkeypatch.setattr(laptop_run, "check_repository", lambda: None)
    monkeypatch.setattr(laptop_run, "git", lambda *_: "")
    monkeypatch.setattr(laptop_run, "do_the_work", work)
    monkeypatch.setattr(laptop_run, "push_results", lambda _report, passed: pushed.append(passed))
    assert laptop_run.main() == 1
    assert ran == [*laptop_run.COMMANDS, "slow decisions"]
    assert "slow decisions" in pushed[0] and laptop_run.SPEED_CHECK not in pushed[0]


def test_a_command_never_gets_the_keyboard(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test program that sees a keyboard waits for keys when it is done, and the run would stand still."""
    given: list[Any] = []

    def run(_command: list[str], **options: Any) -> laptop_run.subprocess.CompletedProcess[str]:
        given.append(options.get("stdin"))
        return laptop_run.subprocess.CompletedProcess([], 0, stdout="")

    monkeypatch.setattr(laptop_run.subprocess, "run", run)
    laptop_run.run_step("a step", ["a", "command"], {}, [])
    assert given == [laptop_run.subprocess.DEVNULL]


def test_a_speed_is_not_measured_on_a_busy_laptop(monkeypatch: pytest.MonkeyPatch) -> None:
    """The other commands still run, and the report says why the speed was not measured."""
    started: list[str] = []

    async def nothing(_report: list[str]) -> None:
        return None

    def never_calm() -> str:
        raise TimeoutError("the laptop was not calm for 30 minutes: its processor is 80.0% busy")

    monkeypatch.setattr(laptop_run, "wait_until_calm", never_calm)
    monkeypatch.setattr(laptop_run, "database_url_on", lambda _host: "")
    monkeypatch.setattr(laptop_run, "describe_machine", lambda _environment: "")
    monkeypatch.setattr(laptop_run, "check_services", nothing)
    monkeypatch.setattr(laptop_run, "compare_model_server_addresses", nothing)
    monkeypatch.setattr(laptop_run, "run_step", lambda name, *_: started.append(name))
    report: list[str] = []
    assert laptop_run.do_the_work(report, laptop_run.COMMANDS) == ["Level 24 part u"]
    assert started == ["start the services", "Level 24 part u, attempt 1"]
    assert sum("80.0% busy" in line for line in report) == 2
