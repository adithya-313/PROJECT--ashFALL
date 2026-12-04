"""Unit tests for the Docker Compose "console" profile.

WHAT: Parses docker-compose.yml and checks the two console services: their
profile, their localhost-only published ports, their environment switches, the
Testbed API's lack of truth configuration, and that a plain `docker compose up`
still starts exactly the same services as before.

WHY: The console routes are unsigned and read every bank's data, and the Testbed
API is evaluation-side code. Both must stay behind the console profile and off
every non-localhost address.

TERM: profile: a Compose label that keeps a service out of a plain `up` and
starts it only when that profile is requested.
"""

from typing import Any

import yaml

from world.run_identity import REPO_ROOT

COMPOSE_PATH = REPO_ROOT / "docker-compose.yml"
COMPOSE: dict[str, Any] = yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))
SERVICES: dict[str, Any] = COMPOSE["services"]

# Services without a profile on origin/level-20u at 8d1a1ab, read from
# `git show origin/level-20u:docker-compose.yml`. A plain `docker compose up`
# must still start exactly these.
NO_PROFILE_SERVICES = {
    "api",
    "fluent-bit",
    "grafana",
    "loki",
    "nationalsim",
    "outbox-relay",
    "postgres",
    "prometheus",
    "redis",
    "redis-2",
    "redis-3",
    "redpanda",
    "tempo",
}


def test_console_services_have_only_the_console_profile() -> None:
    """console-api and testbed-api exist and carry exactly the console profile."""
    assert SERVICES["console-api"]["profiles"] == ["console"]
    assert SERVICES["testbed-api"]["profiles"] == ["console"]


def test_console_services_publish_only_on_localhost() -> None:
    """Every published port of both console services starts with 127.0.0.1:."""
    for service_name in ("console-api", "testbed-api"):
        for port in SERVICES[service_name]["ports"]:
            assert str(port).startswith("127.0.0.1:"), f"{service_name} publishes {port!r}"


def test_console_api_enables_the_two_switches_and_api_does_not() -> None:
    """console-api turns both feature switches on as strings; the normal api sets neither."""
    console_env = SERVICES["console-api"]["environment"]
    assert console_env["CONSOLE_API_ENABLED"] == "true"
    assert console_env["DECISION_STAGE_SPANS_ENABLED"] == "true"

    api_env = SERVICES["api"]["environment"]
    assert "CONSOLE_API_ENABLED" not in api_env
    assert "DECISION_STAGE_SPANS_ENABLED" not in api_env


def test_console_api_mounts_the_level_18_reports_read_only() -> None:
    """console-api reads the Level 18 saved files where console_service expects them, read-only."""
    volumes = [str(volume) for volume in SERVICES["console-api"]["volumes"]]
    assert "./reports/level_18:/app/reports/level_18:ro" in volumes


def test_testbed_api_has_no_truth_configuration() -> None:
    """testbed-api has no env_file and no volume that mentions truth."""
    testbed = SERVICES["testbed-api"]
    assert "env_file" not in testbed
    for volume in testbed.get("volumes", []):
        assert "truth" not in str(volume).lower()


def test_default_services_are_unchanged() -> None:
    """The services started by a plain `docker compose up` are exactly the old set."""
    without_profile = {
        name for name, service in SERVICES.items() if "profiles" not in service
    }
    assert without_profile == NO_PROFILE_SERVICES
