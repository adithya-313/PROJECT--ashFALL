# File: tests/unit/test_copilot_group.py
# Purpose: The laptop's first start of the copilot refuses before a useless download, and its checks can fail.

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from evaluation import run_copilot_evaluation
from evaluation.copilot_scoring import Checked
from evaluation.run_copilot_evaluation import require_model
from llm.settings import load_llm_settings
from scripts import copilot_group, laptop_run, laptop_run_level25
from scripts.copilot_group import GroupProblem, ask_once, check_laptop, find_in_langfuse, read_env_file, try_the_jobs
from scripts.make_llm_env import env_text
from showcase import level_25_checks

KEYS = ("public", "secret")


@pytest.mark.parametrize(
    ("driver", "free_gb", "reason"),
    [("572.83", 200, "NVIDIA driver"), ("591.44", 12, "disk"), ("580.10", 200, None)],
)
def test_an_unfit_laptop_is_refused_before_the_download(driver: str, free_gb: float, reason: str | None) -> None:
    if reason is None:
        check_laptop({"driver": driver}, free_gb)
        return
    with pytest.raises(GroupProblem, match=f"{reason}.*nothing was downloaded"):
        check_laptop({"driver": driver}, free_gb)


def test_the_check_of_the_laptop_comes_before_anything_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[Any] = []
    old = {"name": "x", "driver": "560.1", "memory_total_mb": 6000, "memory_used_mb": 10}
    monkeypatch.setattr(copilot_group, "read_graphics", lambda: old)
    monkeypatch.setattr(copilot_group, "write_once", lambda: started.append("secrets"))
    monkeypatch.setattr(copilot_group, "start_servers", lambda: started.append("servers"))
    monkeypatch.setattr(copilot_group, "download", lambda: started.append("download"))
    for action in ("download", "start"):
        monkeypatch.setattr("sys.argv", ["copilot_group", action])
        assert copilot_group.main() == 1
    assert started == []


def test_the_secrets_can_be_read_back(tmp_path: Path) -> None:
    text = env_text()
    (tmp_path / "llm.env").write_text(f"# a comment = no value\n{text}", encoding="utf-8")
    values = read_env_file(tmp_path / "llm.env")
    assert values["LANGFUSE_PUBLIC_KEY"].startswith("pk-lf-") and len(values) == len(text.splitlines())


def server(text: str) -> httpx.AsyncClient:
    """A model server that always writes this."""
    def answer(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "model": "m", "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"score": text})}}],
        })
    return httpx.AsyncClient(transport=httpx.MockTransport(answer), base_url="http://llm")


@pytest.mark.anyio
@pytest.mark.parametrize(("status", "sent", "lost"), [(207, 1, 0), (500, 0, 1)])
async def test_one_question_counts_what_langfuse_took(status: int, sent: int, lost: int) -> None:
    log = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(status, json={"errors": []})),
        base_url="http://log",
    )
    result = await ask_once(server("the account scored {score}."), log, KEYS, "a subject")
    assert result["passed_its_check"] is True
    assert (result["records_sent"], result["records_lost"]) == (sent, lost)


@pytest.mark.anyio
async def test_a_call_that_langfuse_does_not_show_is_a_problem(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(copilot_group, "LANGFUSE_SECONDS", 0.01)
    traces = {"data": [{"metadata": {"subject": "mine"}}, {"metadata": None}]}
    http = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200, json=traces)), base_url="http://log"
    )
    await find_in_langfuse(http, KEYS, "mine")
    with pytest.raises(GroupProblem, match="cannot be read back"):
        await find_in_langfuse(http, KEYS, "another")


@pytest.mark.parametrize(("state", "fails"), [("running 0", False), ("running 3", True), ("restarting 1", True)])
def test_a_job_that_had_to_restart_is_a_problem_and_both_are_stopped(
    monkeypatch: pytest.MonkeyPatch, state: str, fails: bool
) -> None:
    commands: list[list[str]] = []

    def run(command: list[str], **_: Any) -> str:
        commands.append(command)
        return state if "inspect" in command else "text"

    monkeypatch.setattr(copilot_group, "run", run)
    monkeypatch.setattr(copilot_group, "JOB_WATCH_SECONDS", 0)
    if fails:
        with pytest.raises(GroupProblem, match="does not keep running"):
            try_the_jobs("postgresql://x")
    else:
        assert try_the_jobs("postgresql://x") == {"case-reasons": state, "case-copilot": state}
    assert commands[-1][-3:] == ["stop", "case-reasons", "case-copilot"]


@pytest.mark.anyio
async def test_the_evaluation_asks_for_its_model_before_it_simulates_a_world() -> None:
    def client(served: str) -> httpx.AsyncClient:
        answer = httpx.Response(200, json={"data": [{"id": served}]})
        return httpx.AsyncClient(transport=httpx.MockTransport(lambda _request: answer), base_url="http://llm")

    await require_model(client("right"), "right")
    with pytest.raises(RuntimeError, match="not right"):
        await require_model(client("wrong"), "right")


def test_the_laptop_run_pushes_every_file_the_showcase_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    pushed = {file for _, files in laptop_run_level25.COMMANDS.values() for file in files}
    source = Path(level_25_checks.__file__).read_text(encoding="utf-8")
    read = {part.split('"')[0] for part in source.split('read_report("')[1:]}
    assert len(read) >= 6
    assert {f"reports/copilot/{name}" for name in read} <= pushed
    for name in ("BRANCH", "COMMANDS", "UNFINISHED", "SEARCHES", "SPEED_CHECK", "NEEDS_A_CALM_LAPTOP", "REPORT_PATH",
                 "LEFTOVERS"):
        monkeypatch.setattr(laptop_run, name, getattr(laptop_run, name))
    laptop_run_level25.set_up()
    assert set(laptop_run.NEEDS_A_CALM_LAPTOP) <= set(laptop_run.COMMANDS)
    assert laptop_run.SPEED_CHECK in laptop_run.COMMANDS


def test_the_secrets_of_langfuse_never_reach_the_pushed_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "envs").mkdir()
    (tmp_path / "envs" / "llm.env").write_text(env_text(), encoding="utf-8")
    values = read_env_file(tmp_path / "envs" / "llm.env")
    words = ("KEY", "SECRET", "PASS", "SALT")
    secret = [value for name, value in values.items() if any(word in name for word in words)]
    monkeypatch.setattr(laptop_run, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(laptop_run, "REPORT_PATH", tmp_path / "run.txt")
    monkeypatch.setattr(laptop_run, "git", lambda *_: "")
    laptop_run.push_results([*secret, values["DATABASE_URL"]], [])
    text = (tmp_path / "run.txt").read_text(encoding="utf-8")
    assert len(secret) >= 8 and not any(value in text for value in secret)


def test_the_group_serves_the_model_that_is_asked_for() -> None:
    assert load_llm_settings().model in copilot_group.REPO_ROOT.joinpath("docker-compose.llm.yml").read_text("utf-8")


def test_a_download_goes_on_after_a_broken_connection_and_ends_when_it_never_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outcomes = [1, 1, 0, 0]  # The images arrive with the third try, the model with the first.
    commands: list[list[str]] = []

    def run(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, outcomes.pop(0) if outcomes else 1)

    monkeypatch.setattr(copilot_group.subprocess, "run", run)
    monkeypatch.setattr(copilot_group, "DOWNLOAD_PAUSE_SECONDS", 0)
    copilot_group.download()
    assert [("pull" in command) for command in commands] == [True, True, True, False]
    assert load_llm_settings().model in commands[-1][-1]
    with pytest.raises(GroupProblem, match="what has arrived is kept"):
        copilot_group.download()


def test_the_leftovers_of_level_24_do_not_stop_the_run_but_another_change_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real repository, because git itself decides which paths the check passes over."""
    def git(*arguments: str) -> None:
        subprocess.run(["git", *arguments], cwd=tmp_path, check=True, capture_output=True)

    files = [*laptop_run_level25.LEFTOVERS, "core.py"]
    assert len(files) == 4
    for name in files:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("old", encoding="utf-8")
    git("init", "-q", "-b", laptop_run_level25.BRANCH)
    git("config", "user.name", laptop_run.OWNER)
    git("config", "user.email", "owner@example.com")
    git("add", ".")
    git("commit", "-q", "-m", "start")
    for name in ("REPO_ROOT", "BRANCH", "COMMANDS", "UNFINISHED", "SEARCHES", "SPEED_CHECK", "NEEDS_A_CALM_LAPTOP",
                 "REPORT_PATH", "LEFTOVERS"):
        monkeypatch.setattr(laptop_run, name, getattr(laptop_run, name))
    laptop_run_level25.set_up()
    monkeypatch.setattr(laptop_run, "REPO_ROOT", tmp_path)
    for name in laptop_run_level25.LEFTOVERS:
        (tmp_path / name).write_text("left by Level 24", encoding="utf-8")
    laptop_run.check_repository()
    (tmp_path / "core.py").write_text("new", encoding="utf-8")
    with pytest.raises(laptop_run.RunStopped, match="core.py"):
        laptop_run.check_repository()


@pytest.mark.anyio
@pytest.mark.parametrize(("passed", "problem"), [(True, None), (False, "does not pass the check")])
async def test_a_model_that_answers_nonsense_stops_the_first_start(
    monkeypatch: pytest.MonkeyPatch, passed: bool, problem: str | None
) -> None:
    """On 29 December 2026 both questions came back as nonsense, and the run went on for hours."""
    async def ask(_llm: Any, _log: Any, _keys: Any, subject: str) -> dict[str, Any]:
        lost = int("without" in subject)
        return {"passed_its_check": passed, "records_sent": 1 - lost, "records_lost": lost}

    async def found(*_: Any) -> None:
        """The call is in the log."""

    monkeypatch.setattr(copilot_group, "ask_once", ask)
    monkeypatch.setattr(copilot_group, "find_in_langfuse", found)
    monkeypatch.setattr(copilot_group, "run", lambda *_, **__: "")
    if problem is None:
        assert set(await copilot_group.try_the_servers(KEYS)) == {"with_langfuse", "langfuse_stopped"}
        return
    with pytest.raises(GroupProblem, match=problem):
        await copilot_group.try_the_servers(KEYS)


@pytest.mark.anyio
@pytest.mark.parametrize(("status", "worlds"), [("not_grounded", 1), ("grounded", 5)])
async def test_the_evaluation_stops_after_one_world_when_no_text_may_be_shown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: str, worlds: int
) -> None:
    played: list[int] = []

    async def world(seed: int, *_: Any) -> SimpleNamespace:
        played.append(seed)
        check = Checked(seed, status, "live", True, "case_reasons", 5, (), (), 2.0, 200, 40)
        text = {"case_id": f"{seed}", "status": status, "copilot": "a", "template": "b", "cautions": ""}
        return SimpleNamespace(checks=[check] * 40, texts=[text] * 40, requests=[], reasons={})

    async def right_model(*_: Any) -> None:
        """The server has the model."""

    monkeypatch.setattr(run_copilot_evaluation, "explain_world", world)
    monkeypatch.setattr(run_copilot_evaluation, "require_model", right_model)
    for name in ("running_services", "require_services", "load_account_calibrator", "load_explainer", "get_gpu_stats"):
        monkeypatch.setattr(run_copilot_evaluation, name, lambda *_: None)
    monkeypatch.setattr(run_copilot_evaluation, "REPORT_DIR", tmp_path)
    await run_copilot_evaluation.evaluate("http://llm")
    assert len(played) == worlds
    assert len(json.loads((tmp_path / "evaluation.json").read_text(encoding="utf-8"))["checks"]) == 40 * worlds


def test_the_short_run_measures_the_decisions_and_leaves_the_rest_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("BRANCH", "COMMANDS", "UNFINISHED", "SEARCHES", "SPEED_CHECK", "NEEDS_A_CALM_LAPTOP", "REPORT_PATH",
                 "LEFTOVERS"):
        monkeypatch.setattr(laptop_run, name, getattr(laptop_run, name))
    laptop_run_level25.set_up(speed_only=True)
    names = list(laptop_run.COMMANDS)
    assert (names[0], names[-1]) == ("start the copilot group", "stop the copilot group")
    assert names[1:-1] == ["decisions beside a busy copilot"]
    touched = [file for _, files in laptop_run.COMMANDS.values() for file in files]
    touched += laptop_run.UNFINISHED.values()
    others = ("evaluation", "texts", "review", "soak")
    assert not [file for file in touched if any(name in file for name in others)]
