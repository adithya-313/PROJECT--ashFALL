# File: tests/unit/test_llm_compose.py
# Purpose: The LLM group stays out of the normal stack and off the network, and its two jobs find every file they need.

import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from llm.settings import load_llm_settings
from scripts.make_llm_env import env_text, write_once

REPO_ROOT = Path(__file__).resolve().parents[2]


def services_of(file_name: str) -> dict[str, Any]:
    """The services of one Compose file."""
    found: dict[str, Any] = yaml.safe_load((REPO_ROOT / file_name).read_text(encoding="utf-8"))["services"]
    return found


SERVICES = services_of("docker-compose.llm.yml")
MAIN_SERVICES = services_of("docker-compose.yml")


def test_nothing_starts_by_itself_or_replaces_a_service_of_the_normal_stack() -> None:
    assert all(service["profiles"] == ["llm"] for service in SERVICES.values())
    assert not set(SERVICES) & set(MAIN_SERVICES)


def test_every_port_is_only_open_on_this_machine_and_free() -> None:
    used = {str(port).rsplit(":", 2)[-2] for service in MAIN_SERVICES.values() for port in service.get("ports", [])}
    ports = [port for service in SERVICES.values() for port in service.get("ports", [])]
    assert ports and all(port.startswith("127.0.0.1:") for port in ports)
    assert not {port.split(":")[1] for port in ports} & used


def test_the_server_loads_the_model_the_client_asks_for() -> None:
    command = SERVICES["llm"]["command"]
    assert command[command.index("--model") + 1] == load_llm_settings().model
    assert load_llm_settings().max_answer_tokens < int(command[command.index("--max-model-len") + 1])


def container_files(service: dict[str, Any], app: Path) -> None:
    """Puts into `app` only what the image copies and the service mounts. Files that are not in git are left out."""
    pairs = []
    for line in (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines():
        if line.startswith("COPY "):
            _, source, target = shlex.split(line)
            pairs.append((source, target))
    for volume in service["volumes"]:
        source, target, _ = volume.split(":")
        pairs.append((source, target.removeprefix("/app/")))
    for source, target in pairs:
        origin, place = REPO_ROOT / source, app / target
        if origin.is_dir():
            shutil.copytree(origin, place, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
        elif origin.is_file():
            place = place / origin.name if target.endswith((".", "/")) else place
            place.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(origin, place)


@pytest.mark.parametrize(
    ("name", "program"),
    [
        (
            "case-reasons",
            "import decisions.case_reason_worker as w, decisions.case_reasons as r; r.load_case_reasons_config(); "
            "r.load_yaml(r.REASON_CODES_PATH)['features']; r.get_default_settings(); "
            "from decisions.mule_account_model import account_model_feature_names as n; "
            "assert len(r.account_score_matrix([dict.fromkeys(n(), 1)])[0]) == 42; "
            "assert w.ACCOUNT_CARD_PATH.is_file(); w.load_known_banks()",
        ),
        (
            "case-copilot",
            "import decisions.case_copilot_worker as w, decisions.copilot_facts as f; w.load_llm_settings(); "
            "w.load_prompt(w.PROMPT_NAME, w.PROMPT_VERSION); f.load_yaml(f.FACT_WORDS_PATH)['facts']; "
            "w.load_known_banks()",
        ),
    ],
)
def test_a_job_finds_all_its_code_and_settings_inside_the_container(name: str, program: str, tmp_path: Path) -> None:
    app = tmp_path / "app"
    app.mkdir()
    container_files(SERVICES[name], app)
    shutil.copy(REPO_ROOT / ".env.example", app / ".env")
    result = subprocess.run(
        [sys.executable, "-c", program], cwd=app, env={"PYTHONPATH": str(app), "PATH": "/usr/bin"},
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr[-1500:]


def test_the_secrets_are_new_each_time_and_never_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "llm.env"
    assert write_once(path) is True
    first = path.read_text(encoding="utf-8")
    assert write_once(path) is False
    assert path.read_text(encoding="utf-8") == first != env_text()
    values = dict(line.split("=", 1) for line in first.splitlines())
    assert len(values["ENCRYPTION_KEY"]) == 64
    assert values["LANGFUSE_PUBLIC_KEY"] == values["LANGFUSE_INIT_PROJECT_PUBLIC_KEY"]
    assert values["POSTGRES_PASSWORD"] in values["DATABASE_URL"]


def test_the_secrets_stay_out_of_git_and_the_jobs_keep_their_own_database() -> None:
    ignored = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "envs/llm.env" in ignored
    # Docker lets the later file win. Langfuse's DATABASE_URL must not replace the one of the copilot's job.
    assert SERVICES["case-copilot"]["env_file"] == ["envs/llm.env", ".env"]
