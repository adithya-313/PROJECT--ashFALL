# File: showcase/level_19_live.py
# Purpose: Starts, and always removes again, the private live stack the FULL Level 19 showcase runs against: a
#          throwaway database, Redis database 7, a throwaway Kafka topic, the container API and outbox relay
#          started with a local override, and the live pipeline script.
"""
WHAT: LiveStack makes the container API serve bank_0 on models_with_fallback in live mode, with the real Triton
model, and keeps the live pipeline script running beside it.

WHY: The showcase has to show real decisions through the real container, but it must not change the owner's
database, Redis data or repository files. Everything here is created under a name of its own and removed in stop(),
which runs even after a failed check (it is also registered with atexit).

HOW THE OVERRIDE WORKS: a docker compose override file and a copy of config/bank_api.yaml are written to a
temporary folder. They set the database, the Redis database, the signing secrets, the registry key, the stage-span
switch and bank_0's modes for the API and the relay only. Nothing in the repository changes.

FAILING EARLY AND KEEPING THE LOG: nothing is built unless every service in SERVICES_THAT_MUST_RUN is running; the
error names the ones that are not, and nothing is restarted for you. If the start fails after the pipeline script
was launched, its pipeline.log is copied into the showcase's evidence folder before the temporary folder is
removed, and the error message carries that path.

TERM: live stack = the containers and processes one FULL showcase run starts for itself.
"""

from __future__ import annotations

import asyncio
import atexit
import inspect
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import asyncpg
import httpx
import orjson
import redis
import yaml
from pydantic import SecretStr

from api.v1.bank_clients import SignedHttpBankClient
from api.v1.bank_keys import issue_api_key
from core.config import config
from core.config_validator import load_yaml
from core.event_clock import WallClock
from features.account_keys import watermark_key_for_payment_partition
from features.ingest_watermark import get_bank_watermark
from showcase.summary import REPORTS_DIR, level_folder_name

REPO_ROOT = Path(__file__).resolve().parent.parent
BANKS = ("bank_0", "bank_1", "bank_2")
DATABASE_NAME = "ashfall_l19_showcase"
REDIS_DATABASE = 7
TOPIC = "l19.showcase.upi.payments"
# 127.0.0.1 and not localhost: on Windows localhost leads to ::1 first, a second way into Docker. One way is easier to
# reason about when a connection breaks (A-081 d).
API_URL = "http://127.0.0.1:8000"
TRITON_READY_URL = "http://127.0.0.1:8003/v2/health/ready"
PIPELINE_START_ATTEMPTS = 3
SERVICES_THAT_MUST_RUN = ("postgres", "redis", "redpanda", "triton", "nationalsim")


class PipelineStoppedEarly(RuntimeError):
    """The live pipeline script exited before it had consumed the first payment."""


def compose(override: Path | None, *args: str, check: bool = True) -> str:
    """Runs one docker compose command (with the override file when given) and returns its output."""
    command = ["docker", "compose", "-f", "docker-compose.yml"]
    if override is not None:
        command += ["-f", str(override)]
    done = subprocess.run(command + ["--profile", "serving", *args], capture_output=True, text=True, cwd=REPO_ROOT)
    if check and done.returncode != 0:
        raise RuntimeError(f"docker compose {' '.join(args)} failed: {done.stderr[-800:]}")
    return done.stdout


def running_services() -> set[str]:
    """The compose services that are running now."""
    return set(compose(None, "ps", "--format", "{{.Service}}").split())


def env_file_value(file: str, name: str) -> str:
    """One value from a KEY=value file; a missing file or key raises."""
    for line in (REPO_ROOT / file).read_text(encoding="utf-8").splitlines():
        if line.startswith(name + "="):
            return line.split("=", 1)[1]
    raise ValueError(f"{name} not found in {file}")


def require_services(running: set[str]) -> None:
    """
    Stops a showcase before anything is built when a service the live stack depends on is down.

    Input: running, the names of the compose services that are running now.
    Raises: RuntimeError naming each missing service and the command that starts it. Nothing is restarted here.
    """
    missing = [name for name in SERVICES_THAT_MUST_RUN if name not in running]
    if missing:
        raise RuntimeError(
            "; ".join(f"{name} is not running — start it with docker compose up -d {name}" for name in missing)
        )


def evidence_folder() -> Path:
    """
    The evidence folder of the showcase that is starting the stack, where a failed start leaves its log.

    The level comes from the outermost showcase level module on the call stack, so it is right for --level, --all
    and the console demo alike; the part comes from --part, matching the report folder the CLI writes to. A caller
    with no level module above it (not a showcase run) gets reports/showcase/live_stack/evidence.
    """
    level: int | None = None
    # The stack is listed innermost first, so the last match is the module whose check the framework is running.
    for frame in inspect.stack(context=0):
        match = re.match(r"showcase\.level_(\d+)", frame.frame.f_globals["__name__"])
        if match and frame.frame.f_globals["__name__"] != __name__:
            level = int(match.group(1))
    if level is None:
        return REPORTS_DIR / "live_stack" / "evidence"
    folder = REPORTS_DIR / level_folder_name(level)
    if "--part" in sys.argv:
        folder = folder / f"part_{sys.argv[sys.argv.index('--part') + 1]}"
    return folder / "evidence"


def database_host_seen_from_here() -> str:
    """
    The name under which this computer, not a container, reaches Postgres. Normally "localhost".

    On Windows "localhost" first means the newer address ::1. If another program answers there, for example a relay
    left behind by WSL, Postgres seems to be down although Docker runs it on 127.0.0.1. Setting TEST_DATABASE_URL to an
    address with 127.0.0.1 avoids that, as in showcase/isolation.py. Only its host is used here, because the live stack
    creates a database of its own.
    Example: TEST_DATABASE_URL=postgresql://user:password@127.0.0.1:5432/ashfall -> "127.0.0.1"
    """
    test_url = os.environ.get("TEST_DATABASE_URL")
    if not test_url:
        return "localhost"
    host = urlsplit(test_url).hostname
    if host is None:
        raise ValueError("TEST_DATABASE_URL is set but names no host")
    return host


@dataclass
class LiveStack:
    """The running live stack. Create it with `await LiveStack.start()`, remove it with stop()."""

    temp_dir: Path
    override: Path
    run_id: str
    secrets_by_bank: dict[str, str]
    previously_running: set[str]
    console: bool = False
    clients: dict[str, SignedHttpBankClient] = field(default_factory=dict)
    http: httpx.AsyncClient | None = None
    pipeline: subprocess.Popen[bytes] | None = None
    pipeline_log: Path | None = None
    store: Any = None
    saved_secrets: dict[str, Any] = field(default_factory=dict)
    stopped: bool = False
    host_database_url: str = ""
    container_database_url: str = ""
    pipeline_start_attempts: int = 0
    # More settings for the API container, for example {"WORKER_COUNT": "4"}, and how many registry connections each of
    # its processes may hold (None keeps config/nationalsim.yaml). reconfigure_api applies changed values.
    api_environment: dict[str, str] = field(default_factory=dict)
    registry_connections: int | None = None

    @property
    def watermark_key(self) -> str:
        """The Redis key of the payment watermark of partition 0."""
        return watermark_key_for_payment_partition(partition=0)

    @classmethod
    async def start(cls, run_id: str, *, console: bool = False) -> LiveStack:
        """
        Builds everything, starts it and waits until the API and the model answer.

        Input: run_id, the 16-hex id the showcase world will carry (the pipeline closes days for that run).
        console: when True, the stack's API also mounts the read-only console routes and keeps stage timing on.
        Raises: RuntimeError when a required service is not running (nothing is built) or does not come up. A partly
        built stack is removed first; if the pipeline had written a log, a copy is kept and named in the error.
        """
        previously_running = running_services()
        require_services(previously_running)
        temp_dir = Path(tempfile.mkdtemp(prefix="showcase19_"))
        stack = cls(
            temp_dir=temp_dir,
            override=temp_dir / "override.yml",
            run_id=run_id,
            secrets_by_bank={bank: secrets.token_hex(32) for bank in BANKS},
            previously_running=previously_running,
            console=console,
        )
        atexit.register(stack.stop_sync)
        try:
            await stack._build()
        except BaseException as error:
            kept: Path | None = None
            try:
                # An interrupt or cancel is not a start-up fault, so only real errors keep a log.
                if isinstance(error, Exception):
                    kept = stack._keep_pipeline_log()
            finally:
                # The stack is removed even when the copy itself fails.
                stack.stop_sync()
            if kept is None:
                raise
            # A stopped pipeline keeps its own type, which callers and reports already know.
            kind = PipelineStoppedEarly if isinstance(error, PipelineStoppedEarly) else RuntimeError
            raise kind(f"{type(error).__name__}: {error} (pipeline log kept at {kept})") from error
        return stack

    def _keep_pipeline_log(self) -> Path | None:
        """
        Copies pipeline.log out of the temporary folder and returns the copy's path.

        Returns None when the start failed before the pipeline was launched, so there is no log to keep.
        Raises OSError when the copy cannot be written.
        """
        if self.pipeline_log is None or not self.pipeline_log.is_file():
            return None
        folder = evidence_folder()
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        kept = folder / f"pipeline_failed_{stamp}.log"
        shutil.copyfile(self.pipeline_log, kept)
        return kept

    def _write_override(self, container_database_url: str) -> None:
        """Writes the compose override and the bank_0 config copy into the temporary folder."""
        text = (REPO_ROOT / "config" / "bank_api.yaml").read_text(encoding="utf-8")
        head, tail = text.split("decision_scoring_mode:", 1)
        tail = tail.replace("bank_0: unscored", "bank_0: models_with_fallback", 1)
        head = head.replace("bank_0: shadow", "bank_0: live", 1)
        bank_config = self.temp_dir / "bank_api.yaml"
        bank_config.write_text(head + "decision_scoring_mode:" + tail, encoding="utf-8")
        dpip_key = env_file_value("envs/nationalsim.env", "NATIONALSIM_DPIP_KEY")
        secret_lines = "".join(
            f"      BANK_SIGNING_SECRET_{bank.upper()}: {secret}\n" for bank, secret in self.secrets_by_bank.items()
        )
        extra_environment = "".join(f"      {name}: \"{value}\"\n" for name, value in self.api_environment.items())
        extra_volume = ""
        if self.registry_connections is not None:
            registry_config = self._registry_config_copy(self.registry_connections)
            extra_volume = f"      - {registry_config.as_posix()}:/app/config/nationalsim.yaml:ro\n"
        self.override.write_text(
            "services:\n  api:\n    environment:\n"
            f"      DATABASE_URL: {container_database_url}\n"
            f"      REDIS_URL: redis://redis:6379/{REDIS_DATABASE}\n"
            "      DECISION_STAGE_SPANS_ENABLED: \"true\"\n"
            + ("      CONSOLE_API_ENABLED: \"true\"\n" if self.console else "")
            + f"      DPIP_PARTICIPANT_KEY: {dpip_key}\n{secret_lines}{extra_environment}"
            f"    volumes:\n      - {bank_config.as_posix()}:/app/config/bank_api.yaml:ro\n{extra_volume}"
            "  outbox-relay:\n    environment:\n"
            f"      DATABASE_URL: {container_database_url}\n      KAFKA_UPI_TOPIC: {TOPIC}\n",
            encoding="utf-8",
        )

    def _registry_config_copy(self, connections: int) -> Path:
        """
        Writes a copy of config/nationalsim.yaml in which each API process may hold this many registry connections,
        and returns its path. Both pool numbers get the same value, as in the original file.
        """
        settings = load_yaml(REPO_ROOT / "config" / "nationalsim.yaml")
        for key in ("client_max_connections", "client_max_keepalive_connections"):
            settings["nationalsim"][key]["value"] = connections
        copy = self.temp_dir / "nationalsim.yaml"
        copy.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
        return copy

    async def reconfigure_api(self, environment: dict[str, str], registry_connections: int | None) -> None:
        """
        Starts the API container again with other settings and waits until it answers. The database, Redis, the relay
        and the pipeline keep running, so two settings can be compared on the same data.
        """
        self.api_environment = environment
        self.registry_connections = registry_connections
        self._write_override(self.container_database_url)
        compose(self.override, "up", "-d", "--no-deps", "--force-recreate", "api")
        await self._wait_until_up()

    async def _build(self) -> None:
        """The start-up steps, in order."""
        user = compose(None, "exec", "-T", "postgres", "printenv", "POSTGRES_USER").strip()
        database_url = env_file_value(".env", "DATABASE_URL")
        container_url = database_url.rsplit("/", 1)[0] + "/" + DATABASE_NAME
        host_url = container_url.replace("@postgres:", f"@{database_host_seen_from_here()}:")
        self.host_database_url = host_url
        self.container_database_url = container_url
        self._write_override(container_url)

        compose(
            None, "exec", "-T", "postgres", "dropdb", "-U", user, "--force", "--if-exists", DATABASE_NAME, check=False
        )
        compose(None, "exec", "-T", "postgres", "createdb", "-U", user, DATABASE_NAME)
        child_env = {**os.environ, "DATABASE_URL": host_url}
        subprocess.run(
            [sys.executable, "-B", "scripts/run_migrations.py"], check=True, capture_output=True, cwd=REPO_ROOT,
            env=child_env,
        )
        connection = await asyncpg.connect(host_url)
        try:
            # The bank role may not create tables, so the owner makes the daily partitions first, as replay does.
            await connection.execute(
                "SELECT create_feature_log_partition(d::date), create_account_snapshots_partition(d::date) "
                "FROM generate_series(DATE '2026-08-31', current_date + 2, interval '1 day') AS d"
            )
            keys = {bank: (await issue_api_key(connection, bank))[1] for bank in BANKS}
        finally:
            await connection.close()

        compose(self.override, "up", "-d", "--build", "triton", "api", "outbox-relay")
        for name in BANKS:
            self.saved_secrets[name] = getattr(config, f"bank_signing_secret_{name}")
            setattr(config, f"bank_signing_secret_{name}", SecretStr(self.secrets_by_bank[name]))
        self.http = httpx.AsyncClient(base_url=API_URL, timeout=30.0)
        await self._wait_until_up()
        self.clients = {bank: SignedHttpBankClient(self.http, bank, keys[bank], WallClock()) for bank in BANKS}

        self.store = redis.Redis.from_url(f"redis://localhost:6379/{REDIS_DATABASE}")
        self.pipeline_log = self.temp_dir / "pipeline.log"
        # The pipeline opens its database connections as it starts; on Windows one of them is now and then reset
        # by Docker's network. That is a start-up flake, not a pipeline fault, so the start is tried up to three
        # times. A pipeline that dies after the first payment was consumed is NOT restarted: it fails the run.
        for attempt in range(1, PIPELINE_START_ATTEMPTS + 1):
            self.launch_pipeline("2026-08-31", {})
            try:
                await self._send_primer()
            except PipelineStoppedEarly:
                if attempt == PIPELINE_START_ATTEMPTS:
                    raise
                continue
            self.pipeline_start_attempts = attempt
            return

    def launch_pipeline(self, closed_through: str, extra_environment: dict[str, str]) -> None:
        """
        Starts scripts/run_live_bank_pipeline.py on this stack's database, Redis and topic, and writes its output to
        pipeline_log.

        closed_through: the last day whose closing is done, for example "2026-08-31". Later days get closed.
        extra_environment: switches for the script, for example {"LIVE_ACCOUNT_RISK_ENABLED": "true"}.
        """
        assert self.pipeline_log is not None
        child_env = {
            **os.environ,
            "DATABASE_URL": self.host_database_url,
            "REDIS_URL": f"redis://localhost:6379/{REDIS_DATABASE}",
            "KAFKA_BOOTSTRAP_SERVERS": "localhost:19092",
            "KAFKA_UPI_TOPIC": TOPIC,
            "PYTHONPATH": str(REPO_ROOT),
            **extra_environment,
        }
        with self.pipeline_log.open("wb") as log:
            self.pipeline = subprocess.Popen(
                [sys.executable, "-B", "scripts/run_live_bank_pipeline.py", "--run-id", self.run_id,
                 "--closed-through", closed_through],
                stdout=log, stderr=subprocess.STDOUT, cwd=REPO_ROOT, env=child_env,
            )

    def stop_pipeline(self) -> None:
        """Ends the pipeline script and waits for it. Does nothing when it is not running."""
        if self.pipeline is None or self.pipeline.poll() is not None:
            return
        self.pipeline.terminate()
        try:
            self.pipeline.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.pipeline.kill()

    async def _wait_until_up(self) -> None:
        """Waits up to two minutes for the API and for Triton to answer."""
        assert self.http is not None
        for _ in range(60):
            try:
                api_ok = (await self.http.get("/health")).status_code == 200
                async with httpx.AsyncClient() as triton_client:
                    triton_ok = (await triton_client.get(TRITON_READY_URL)).status_code == 200
                if api_ok and triton_ok:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(2)
        raise RuntimeError("the API or Triton did not become ready within two minutes")

    async def _send_primer(self) -> None:
        """
        Posts one payment so the payment watermark exists before the world's first decision, and waits until the
        pipeline has consumed it and every bank has a full watermark. Without it the decisions would be no_watermark.
        """
        primer = {
            "payment_id": f"{self.run_id}-primer", "side": "debit", "account_id": "acc_primer",
            "counterparty_bank_id": "bank_1", "sender_bank_id": "bank_0", "receiver_bank_id": "bank_1",
            "amount_paise": 100, "event_time": "2026-09-01T00:00:00+05:30", "status": "success",
            "payee_type": "person", "channel": "upi_app",
        }
        await self.clients["bank_0"].post("/v1/transactions", orjson.dumps(primer), uuid.uuid4().hex)
        for _ in range(240):
            if self.pipeline is not None and self.pipeline.poll() is not None:
                raise PipelineStoppedEarly(f"the live pipeline stopped early: {self.pipeline_log}")
            # A bank's watermark exists only when the payments AND all four pollers have recorded one.
            if all(get_bank_watermark(self.store, bank) is not None for bank in BANKS):
                return
            await asyncio.sleep(0.5)
        raise RuntimeError("the bank watermarks did not appear within two minutes")

    def pipeline_running(self) -> bool:
        """True while the live pipeline script is alive."""
        return self.pipeline is not None and self.pipeline.poll() is None

    def stop_sync(self) -> None:
        """Removes everything this stack created and restores the services to how they were. Safe to call twice."""
        if self.stopped:
            return
        self.stopped = True
        self.stop_pipeline()
        for name, value in self.saved_secrets.items():
            setattr(config, f"bank_signing_secret_{name}", value)
        # Recreate the API and the relay WITHOUT the override, or leave them stopped if they were stopped before.
        compose(None, "stop", "api", "outbox-relay", check=False)
        compose(None, "rm", "-f", "api", "outbox-relay", check=False)
        if "outbox-relay" in self.previously_running:
            compose(None, "up", "-d", "--no-deps", "outbox-relay", check=False)
        if "api" in self.previously_running:
            compose(None, "up", "-d", "--no-deps", "api", check=False)
        user = compose(None, "exec", "-T", "postgres", "printenv", "POSTGRES_USER", check=False).strip()
        compose(None, "exec", "-T", "postgres", "dropdb", "-U", user, "--force", "--if-exists", DATABASE_NAME,
                check=False)
        redis.Redis.from_url(f"redis://localhost:6379/{REDIS_DATABASE}").flushdb()
        compose(None, "exec", "-T", "redpanda", "rpk", "topic", "delete", TOPIC, check=False)
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    async def stop(self) -> None:
        """Closes the HTTP client and removes the stack."""
        if self.http is not None:
            await self.http.aclose()
        await asyncio.to_thread(self.stop_sync)
