# File: tests/unit/test_burst_capacity.py
# Purpose: Level 24a: the burst measurement counts every request, and its settings reach the API container.

from pathlib import Path
from typing import Any

import pytest

import showcase.level_19_live as live
from benchmarks.burst_capacity import Answer, load_plan, summarise
from core.config_validator import load_yaml
from nationalsim.bank_client import load_registry_pool_settings


def test_every_request_is_counted_as_model_rules_or_lost() -> None:
    answers = [Answer("model", 10.0)] * 97 + [
        Answer("rules:timeout", 40.0), Answer("lost:ReadTimeout", 20_000.0), Answer("lost:500", 15.0),
    ]
    summary = summarise(answers)
    assert (summary["model"], summary["rules"], summary["lost"]) == (97, 1, 2)
    assert summary["requests"] == 100
    assert summary["caller_p50_ms"] == 10.0
    assert summary["caller_p99_ms"] > 40.0


def test_the_plan_starts_with_the_committed_settings_and_changes_one_thing_at_a_time() -> None:
    settings = load_plan()["settings"]
    names = list(settings)
    assert names[0] == "today"
    base = settings["database_connections_ready"]
    for name in names[2:]:
        assert sum(settings[name][key] != base[key] for key in base) == 1, name


def test_the_settings_reach_the_api_container(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live, "env_file_value", lambda file, name: "key")

    def override(**extra: Any) -> dict[str, Any]:
        stack = live.LiveStack(
            temp_dir=tmp_path, override=tmp_path / "override.yml", run_id="ab" * 8,
            secrets_by_bank={bank: "secret" for bank in live.BANKS}, previously_running=set(), **extra,
        )
        stack._write_override("postgresql://x")
        services: dict[str, Any] = load_yaml(stack.override)["services"]
        return services

    plain = override()["api"]
    assert "WORKER_COUNT" not in plain["environment"] and len(plain["volumes"]) == 1

    changed = override(api_environment={"WORKER_COUNT": "4"}, registry_connections=96)["api"]
    assert changed["environment"]["WORKER_COUNT"] == "4"
    assert changed["environment"].items() >= plain["environment"].items()
    assert changed["volumes"][1].endswith(":/app/config/nationalsim.yaml:ro")
    assert load_registry_pool_settings(tmp_path / "nationalsim.yaml")[1:] == (96, 96)


@pytest.mark.parametrize(
    ("test_url", "expected"),
    [(None, "localhost"), ("", "localhost"), ("postgresql://user:secret@127.0.0.1:5432/ashfall", "127.0.0.1")],
)
def test_the_live_stack_reaches_postgres_where_the_other_showcases_do(
    monkeypatch: pytest.MonkeyPatch, test_url: str | None, expected: str
) -> None:
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    if test_url is not None:
        monkeypatch.setenv("TEST_DATABASE_URL", test_url)
    assert live.database_host_seen_from_here() == expected
