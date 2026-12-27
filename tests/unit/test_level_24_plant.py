# File: tests/unit/test_level_24_plant.py
# Purpose: A load run does not start while Prometheus cannot reach a part, because its charts would stay empty.

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from benchmarks.in_process_mode import RESULT_MARK, read_arguments
from showcase import level_24_plant
from showcase.level_24_plant import DockerPlant, wait_until_measured

pytestmark = pytest.mark.anyio


def _target(job: str, health: str, error: str = "") -> dict[str, Any]:
    """One entry of Prometheus's list of targets."""
    return {"labels": {"job": job}, "health": health, "lastError": error}


def _prometheus(monkeypatch: pytest.MonkeyPatch, answers: list[list[dict[str, Any]]]) -> None:
    """Answers each question with the next list, and the last list for ever."""
    real_client = httpx.AsyncClient

    def answer(_: httpx.Request) -> httpx.Response:
        targets = answers.pop(0) if len(answers) > 1 else answers[0]
        return httpx.Response(200, json={"data": {"activeTargets": targets}})

    monkeypatch.setattr(
        level_24_plant.httpx, "AsyncClient",
        lambda **options: real_client(transport=httpx.MockTransport(answer), **options),
    )


async def test_it_waits_until_every_target_is_up(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = [
        [_target("ashfall-api", "unknown")],
        [_target("ashfall-api", "up"), _target("live-pipeline", "down", "refused")],
        [_target("ashfall-api", "up"), _target("live-pipeline", "up")],
    ]
    _prometheus(monkeypatch, answers)
    await wait_until_measured(("ashfall-api", "live-pipeline"), pause_seconds=0)
    assert len(answers) == 1, "it returned before the pipeline was reached"


async def test_a_part_out_of_reach_stops_the_run_with_the_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    _prometheus(monkeypatch, [[_target("ashfall-api", "up"), _target("live-pipeline", "down", "connection refused")]])
    with pytest.raises(RuntimeError, match="live-pipeline.*connection refused"):
        await wait_until_measured(("ashfall-api", "live-pipeline"), limit_seconds=0.05, pause_seconds=0.01)


async def test_the_comparison_gets_everything_it_needs_in_its_command(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    It runs in the API's image, which holds no file of the load test. On 27 December 2026 it looked for
    config/load_test.yaml there and failed after everything had been measured.
    """
    commands: list[list[str]] = []

    def run(command: list[str], **_: Any) -> SimpleNamespace:
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout=f"{RESULT_MARK}{{}}", stderr="")

    plant = object.__new__(DockerPlant)
    clients = {"bank_0": SimpleNamespace(api_key="secret-key")}
    plant.stack = SimpleNamespace(override="override.yml", run_id="ab" * 8, clients=clients)
    monkeypatch.setattr(level_24_plant.subprocess, "run", run)
    await plant.compare_ways(4)
    words = commands[0]
    given = read_arguments(words[words.index("benchmarks.in_process_mode") + 1:])
    assert (given.pace, given.model_share_min, given.run_id) == (4, 0.99, "ab" * 8)
    assert not any("secret-key" in word for word in words)


async def test_the_container_that_sends_the_load_has_a_name_that_says_so(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """On 28 December 2026 it had an invented name, was taken for a forgotten container and stopped."""
    commands: list[list[str]] = []

    def run(command: list[str], **_: Any) -> SimpleNamespace:
        commands.append(command)
        if command[1] == "run":
            next(tmp_path.glob("k6_*")).joinpath("summary.json").write_text("{}", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="ashfall_default ", stderr="")

    plant = object.__new__(DockerPlant)
    plant.stack = SimpleNamespace(temp_dir=tmp_path)
    monkeypatch.setattr(level_24_plant.subprocess, "run", run)
    monkeypatch.setattr(level_24_plant, "compose", lambda *_: "an-id")
    await plant.run_k6({})
    words = commands[-1]
    assert words[words.index("--name") + 1].startswith("ashfall-load-test-")
