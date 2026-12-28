# File: showcase/level_24_plant.py
# Purpose: The live plant in Docker, as the load run needs it: change its parts, load it with k6, read its metrics.
"""
What this file does
    benchmarks/load_run.py decides WHAT is measured. This file knows HOW the plant on the author's laptop is started,
    changed and asked. It adds three things to the live stack of Level 19 (showcase/level_19_live.py):
    - switching parts on and off between two measurements, on the same database;
    - running k6 inside Docker's network, right beside the API. The way from Windows into Docker is then not part of
      the measured time. On 27 December 2026 that way dropped connections (A-081 d), which would look like lost
      payments;
    - Prometheus, the program that collects the metrics, so that the numbers of a run can be read afterwards.

The pipeline script runs on Windows and not in a container, as it does in daily use.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import httpx
import orjson

from api.v1.bank_clients import SignedHttpBankClient
from benchmarks.in_process_mode import RESULT_MARK
from benchmarks.load_run import day_the_pipeline_closes, load_plan
from showcase.level_19_checks import _wait_for_triton
from showcase.level_19_live import API_URL, REPO_ROOT, LiveStack, compose

__all__ = ["DockerPlant", "PIPELINE_METRICS_PORT", "PROMETHEUS_URL"]

PROMETHEUS_URL = "http://127.0.0.1:9090"
#: infra/docker/prometheus.yml asks the pipeline on this port.
PIPELINE_METRICS_PORT = 9109
K6_IMAGE = "grafana/k6:1.4.2"
#: The beginning of the name of the container that sends the load. Stopping it ends the measurement.
K6_CONTAINER = "ashfall-load-test"
K6_SCRIPT_FOLDER = REPO_ROOT / "benchmarks" / "k6"
START_SECONDS = 120


async def wait_until_measured(targets: tuple[str, ...], limit_seconds: float = 60, pause_seconds: float = 1) -> None:
    """
    Waits until Prometheus reaches these targets (their names are in infra/docker/prometheus.yml). Asked before the
    load, because a target it cannot reach, for example behind a firewall, only shows as an empty chart afterwards.
    Raises RuntimeError with Prometheus's own words when the time is up.
    """
    deadline = time.monotonic() + limit_seconds
    problems = dict.fromkeys(targets, "not known to Prometheus")
    async with httpx.AsyncClient(base_url=PROMETHEUS_URL, timeout=5) as client:
        while time.monotonic() < deadline:
            try:
                answer = (await client.get("/api/v1/targets")).json()
                health = {item["labels"]["job"]: item for item in answer["data"]["activeTargets"]}
                problems = {
                    name: health[name]["lastError"] or "not asked yet" if name in health else "not in its settings"
                    for name in targets if health.get(name, {}).get("health") != "up"
                }
                if not problems:
                    return
            except (httpx.HTTPError, ValueError) as error:
                problems = {"prometheus": f"{type(error).__name__}: it does not answer"}
            await asyncio.sleep(pause_seconds)
    raise RuntimeError(f"Prometheus does not reach: {problems}")


class DockerPlant:
    """One live plant. Create it with `await DockerPlant.start(run_id)` and remove it with stop()."""

    #: Where k6 finds the API: the name of the container, because k6 runs in the same network.
    api_url_for_k6 = "http://api:8000"
    #: Where this machine finds it.
    api_url = API_URL
    prometheus_url = PROMETHEUS_URL

    def __init__(self, stack: LiveStack) -> None:
        """Use start(); this only keeps the stack."""
        self.stack = stack
        #: More environment variables for the API, for example {"DECISION_STAGE_SPANS_ENABLED": "true"}. They count from
        #: the next use_configuration on.
        self.api_settings: dict[str, str] = {}

    @classmethod
    async def start(cls, run_id: str) -> DockerPlant:
        """Starts the whole stack and Prometheus. Raises RuntimeError when a required service is not running."""
        compose(None, "up", "-d", "prometheus")
        # A Prometheus that was already running still has the settings it read at its own start.
        compose(None, "restart", "prometheus")
        return cls(await LiveStack.start(run_id))

    @property
    def run_id(self) -> str:
        """The 16-character id that every payment of this run starts with."""
        return self.stack.run_id

    @property
    def bank_client(self) -> SignedHttpBankClient:
        """bank_0's own client: it signs every request, as a real bank would."""
        return self.stack.clients["bank_0"]

    @property
    def redis(self) -> Any:
        """The plant's own Redis database, as seen from this machine."""
        return self.stack.store

    def stop_model_server(self) -> None:
        """Stops Triton. The API and the pipeline are not told; they have to notice."""
        compose(None, "stop", "triton")

    async def start_model_server(self) -> None:
        """Starts Triton again and waits until it answers."""
        compose(None, "start", "triton")
        await _wait_for_triton()

    def bank_access(self) -> dict[str, str]:
        """What bank_0 needs to sign its requests. It goes to k6 in a file that is deleted with the plant."""
        return {
            "api_key": self.stack.clients["bank_0"].api_key,
            "signing_secret": self.stack.secrets_by_bank["bank_0"],
        }

    async def use_configuration(self, *, pipeline: bool, live_facts: bool) -> None:
        """
        Switches parts on or off and waits until the plant is ready.

        pipeline: the script that takes in events and closes days. Without it the watermarks stand still, but they
            exist, so decisions are still made by the model.
        live_facts: the money tracer in the API, live account risk in both, and the idle rule. It needs the pipeline.
        """
        if live_facts and not pipeline:
            raise ValueError("live facts are made by the pipeline, so it has to run")
        self.stack.stop_pipeline()
        switch = "true" if live_facts else "false"
        await self.stack.reconfigure_api(
            {**self.api_settings, "MONEY_TRACER_ENABLED": switch, "LIVE_ACCOUNT_RISK_ENABLED": switch}, None
        )
        if not pipeline:
            await wait_until_measured(("ashfall-api",))
            return
        # The pipeline closes the days after this one. "Closed through the 25th" is the midnight that begins the 25th.
        closed_through = day_the_pipeline_closes(self.now()).isoformat()
        self.stack.launch_pipeline(closed_through, {
            "LIVE_ACCOUNT_RISK_ENABLED": switch,
            "IDLE_PARTITION_ADVANCE_ENABLED": switch,
            "LIVE_PIPELINE_METRICS_PORT": str(PIPELINE_METRICS_PORT),
        })
        await self._wait_for_pipeline_metrics()
        await wait_until_measured(("ashfall-api", "live-pipeline"))

    async def _wait_for_pipeline_metrics(self) -> None:
        """Waits until the pipeline has measured its lag once. Every job of it is running by then."""
        async with httpx.AsyncClient(timeout=5) as client:
            for _ in range(START_SECONDS):
                if not self.stack.pipeline_running():
                    raise RuntimeError(f"the pipeline stopped: {self.pipeline_output()[-2000:]}")
                try:
                    page = (await client.get(f"http://127.0.0.1:{PIPELINE_METRICS_PORT}/metrics")).text
                    if "ashfall_cases_per_day{" in page:
                        return
                except httpx.HTTPError:
                    pass  # It has not opened its port yet.
                await asyncio.sleep(1)
        raise RuntimeError("the pipeline did not serve its metrics in time")

    def pipeline_running(self) -> bool:
        """True while the pipeline script is alive."""
        return self.stack.pipeline_running()

    def pipeline_output(self) -> str:
        """Everything the pipeline has written since its last start."""
        assert self.stack.pipeline_log is not None
        return self.stack.pipeline_log.read_text(encoding="utf-8", errors="replace")

    async def run_k6(self, settings: dict[str, Any]) -> dict[str, Any]:
        """
        Runs benchmarks/k6/live_plant.js with these settings and returns its summary.
        Raises RuntimeError with k6's own words when it fails or writes no summary.
        """
        folder = self.stack.temp_dir / f"k6_{uuid.uuid4().hex[:8]}"
        folder.mkdir()
        (folder / "settings.json").write_bytes(orjson.dumps(settings))
        container = compose(None, "ps", "-q", "api").strip()
        network = subprocess.run(
            ["docker", "inspect", "--format", "{{range $name, $_ := .NetworkSettings.Networks}}{{$name}} {{end}}",
             container],
            capture_output=True, text=True, check=True,
        ).stdout.split()[0]
        # Without a name Docker invents one, such as "brave_hopper", which looks like a forgotten container. On 28
        # December 2026 such a one was stopped by hand, and the load run ended with it.
        name = f"{K6_CONTAINER}-{uuid.uuid4().hex[:8]}"
        done = await asyncio.to_thread(
            subprocess.run,
            # "--user 0" lets k6 write its summary into the shared folder on every system.
            ["docker", "run", "--rm", "--name", name, "--user", "0", "--network", network,
             "-v", f"{K6_SCRIPT_FOLDER.as_posix()}:/scripts:ro", "-v", f"{folder.as_posix()}:/load", K6_IMAGE,
             "run", "--quiet", "--no-usage-report", "-e", "LOAD_SETTINGS=/load/settings.json",
             "-e", "LOAD_SUMMARY=/load/summary.json", "/scripts/live_plant.js"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        summary = folder / "summary.json"
        if done.returncode != 0 or not summary.is_file():
            raise RuntimeError(f"k6 ended with code {done.returncode}: {(done.stderr or done.stdout)[-1500:]}")
        result: dict[str, Any] = orjson.loads(summary.read_bytes())
        return result

    async def compare_ways(self, payments_per_second: int) -> dict[str, Any]:
        """
        Runs benchmarks/in_process_mode.py in a second container of the API's image, next to the running API and with
        the same settings, so both ways use the same code, database and model.
        Raises RuntimeError with the end of its output when it fails.
        """
        # "-e NAME" without a value passes the variable on, so the key is not in the command that others can see.
        command = [
            "docker", "compose", "-f", "docker-compose.yml", "-f", str(self.stack.override), "--profile", "serving",
            "run", "--rm", "--no-deps", "-T", "-e", "LOAD_API_KEY",
            "-v", f"{(REPO_ROOT / 'benchmarks').as_posix()}:/app/benchmarks:ro", "api",
            "python", "-m", "benchmarks.in_process_mode", "--run-id", self.run_id, "--api-url", self.api_url_for_k6,
            "--pace", str(payments_per_second), "--model-share-min", str(load_plan()[2]),
        ]
        done = await asyncio.to_thread(
            subprocess.run, command, cwd=REPO_ROOT, env={**os.environ, "LOAD_API_KEY": self.bank_client.api_key},
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        results = [line for line in done.stdout.splitlines() if line.startswith(RESULT_MARK)]
        if done.returncode != 0 or not results:
            raise RuntimeError(f"the in-process comparison failed: {(done.stderr + done.stdout)[-1500:]}")
        result: dict[str, Any] = orjson.loads(results[-1].removeprefix(RESULT_MARK))
        return result

    async def memory_mib(self) -> dict[str, float]:
        """The memory every container uses now, in MiB."""
        shown = await asyncio.to_thread(
            subprocess.run, ["docker", "stats", "--no-stream", "--format", "{{.Name}} {{.MemUsage}}"],
            capture_output=True, text=True, check=True,
        )
        units = {"KiB": 1 / 1024, "MiB": 1.0, "GiB": 1024.0}
        used: dict[str, float] = {}
        for line in shown.stdout.splitlines():
            name, amount = line.split()[:2]
            unit = amount[-3:]
            # A container that is just stopping is shown as "0B".
            used[name] = round(float(amount[:-3]) * units[unit], 1) if unit in units else 0.0
        return used

    async def fetch(self, query: str, *arguments: Any) -> list[dict[str, Any]]:
        """Reads rows from the plant's own database, with the owner's rights."""
        import asyncpg

        connection = await asyncpg.connect(self.stack.host_database_url, timeout=20)
        try:
            return [dict(row) for row in await connection.fetch(query, *arguments)]
        finally:
            await connection.close()

    @staticmethod
    def now() -> datetime:
        """The time in UTC, as Prometheus wants it."""
        return datetime.now(timezone.utc)

    async def stop(self) -> None:
        """Removes everything the plant created. Prometheus keeps running, because other work uses it as well."""
        await self.stack.stop()


