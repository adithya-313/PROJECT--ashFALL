# File: scripts/copilot_group.py
# Purpose: Starts the copilot's Docker group on the laptop, proves that it works, and writes down the memory it takes.
"""
What "start" does, in this order. It stops at the first thing that is wrong, with the reason.
    1. Reads the graphics driver and the free disk space. The image of the model server is a download of 10 GB, so
       a laptop that could not use it must find out before the download.
    2. Writes the local secrets once (scripts/make_llm_env.py) and starts the model server and Langfuse.
    3. Asks the model one real question and finds the call again in Langfuse.
    4. Stops Langfuse and asks again: there must be an answer, and the lost record must be counted.
    5. Brings the database up to the newest migration, starts the two jobs of the copilot, and checks that they keep
       running. Then it stops the two jobs, because the measurements that follow use databases of their own.
    6. Writes reports/copilot/preflight.json with the graphics memory before and after.

"download" does step 1 and then only fetches the images and the model. It takes as long as it needs, goes on after a
broken connection, and can be started again: what has arrived is kept. "start" does it too, in case it was left out.

"stop" stops the group. Nothing is deleted, so the next start needs no download.

Run it with
    python -m scripts.copilot_group download
    python -m scripts.copilot_group start
    python -m scripts.copilot_group stop
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from decisions.case_copilot_worker import PROMPT_NAME, PROMPT_VERSION
from llm.client import LlmClient
from llm.facts import Fact, FactSheet, FactSource, Topic
from llm.grounded_writer import write_grounded
from llm.langfuse_sink import LangfuseSink
from llm.prompts import load_prompt
from llm.settings import load_llm_settings
from llm.tracing import Tracer
from scripts.make_llm_env import ENV_PATH, write_once

__all__ = ["GroupProblem", "ask_once", "check_laptop", "download", "main", "read_env_file"]

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = REPO_ROOT / "reports" / "copilot" / "preflight.json"
COMPOSE = ["docker", "compose", "-f", "docker-compose.yml", "-f", "docker-compose.llm.yml", "--profile", "llm"]
SERVERS = ("llm", "langfuse-db", "langfuse")
JOBS = ("case-reasons", "case-copilot")
LLM_URL, LANGFUSE_URL = "http://127.0.0.1:8004", "http://127.0.0.1:3001"

#: The image uses CUDA 13, which needs this driver or a newer one: docs.vllm.ai/en/v0.35.0/deployment/docker/
OLDEST_DRIVER = 580
#: The image is a download of 10.0 GB (Docker Hub, tag v0.35.0, amd64) and takes more once it is unpacked. How much
#: more is not published, so this is a careful guess with room for the model and for Windows itself.
FREE_DISK_GB = 40
#: Loading the model takes minutes, and building the image of the two jobs downloads their packages.
START_SECONDS = 5400
#: A phone's connection breaks now and then. Every try goes on with the parts that are already there.
DOWNLOAD_TRIES = 10
DOWNLOAD_PAUSE_SECONDS = 15
#: Langfuse stores a record a moment after it has accepted it.
LANGFUSE_SECONDS = 60
#: A job that cannot start ends within seconds and is started again by Docker, which counts it.
JOB_WATCH_SECONDS = 20


class GroupProblem(Exception):
    """The group cannot be used. The message says why, in words for the report."""


def run(command: list[str], *, environment: dict[str, str] | None = None, limit_seconds: float = 600) -> str:
    """Runs one command and returns what it printed. Raises GroupProblem with its last words when it fails."""
    try:
        done = subprocess.run(
            command, capture_output=True, encoding="utf-8", errors="replace", cwd=REPO_ROOT, stdin=subprocess.DEVNULL,
            env={**os.environ, **(environment or {})}, timeout=limit_seconds,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        raise GroupProblem(f"{' '.join(command[:4])}: {type(error).__name__}") from error
    if done.returncode != 0:
        raise GroupProblem(f"{' '.join(command)} failed: {(done.stderr or done.stdout)[-1500:]}")
    return done.stdout


def read_graphics() -> dict[str, Any]:
    """The graphics card as its driver describes it: name, driver version, and memory in MB."""
    fields = "name,driver_version,memory.total,memory.used"
    line = run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]).splitlines()[0]
    name, driver, total, used = (part.strip() for part in line.split(","))
    return {"name": name, "driver": driver, "memory_total_mb": int(total), "memory_used_mb": int(used)}


def check_laptop(graphics: dict[str, Any], free_gb: float) -> None:
    """Raises GroupProblem when the driver is too old or the disk too full. Nothing was downloaded by then."""
    if int(graphics["driver"].split(".")[0]) < OLDEST_DRIVER:
        raise GroupProblem(
            f"the NVIDIA driver is {graphics['driver']}, the model server needs {OLDEST_DRIVER} or newer. Update it "
            "with the NVIDIA app and start again; nothing was downloaded"
        )
    if free_gb < FREE_DISK_GB:
        raise GroupProblem(
            f"only {free_gb:.0f} GB of the disk are free, {FREE_DISK_GB} are needed; nothing was downloaded"
        )


def read_env_file(path: Path) -> dict[str, str]:
    """The names and values of a file with lines like NAME=value."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))


def download() -> None:
    """
    Fetches the images and then the model, without a time limit. Raises GroupProblem when all tries of one failed.

    The model is fetched by a short-lived container of the model server, into the volume the server reads later. That
    way the server never downloads while Docker already counts the time until it must be healthy.
    """
    fetch_model = f"from huggingface_hub import snapshot_download; snapshot_download({load_llm_settings().model!r})"
    steps = {
        "the images": [*COMPOSE, "pull", *SERVERS],
        "the model": [*COMPOSE, "run", "--rm", "--no-deps", "-T", "--entrypoint", "python3", "llm", "-c", fetch_model],
    }
    for name, command in steps.items():
        for attempt in range(1, DOWNLOAD_TRIES + 1):
            print(f"downloading {name}, try {attempt} of {DOWNLOAD_TRIES}", flush=True)
            # The output is not caught, so that the window shows how far the download is.
            if subprocess.run(command, cwd=REPO_ROOT, stdin=subprocess.DEVNULL).returncode == 0:
                break
            time.sleep(DOWNLOAD_PAUSE_SECONDS)
        else:
            raise GroupProblem(f"{name} could not be downloaded. Start it again: what has arrived is kept")


def prepare() -> tuple[dict[str, Any], float]:
    """Checks the laptop, then downloads. Returns the graphics card as it was before, and the free disk space in GB."""
    before = read_graphics()
    free_gb = shutil.disk_usage(REPO_ROOT).free / 1e9
    print(f"driver {before['driver']}, {before['memory_used_mb']} MB of graphics memory used, {free_gb:.0f} GB free")
    check_laptop(before, free_gb)
    write_once()
    download()
    return before, free_gb


def start_servers() -> None:
    """Starts the model server and Langfuse and waits for them. A failure brings the server's own last lines."""
    try:
        run([*COMPOSE, "up", "-d", "--wait", "--wait-timeout", str(START_SECONDS), *SERVERS],
            limit_seconds=START_SECONDS + 60)
    except GroupProblem as problem:
        logs = subprocess.run(
            [*COMPOSE, "logs", "--tail", "40", "--no-color", "llm"], capture_output=True, encoding="utf-8",
            errors="replace", cwd=REPO_ROOT,
        ).stdout
        raise GroupProblem(f"{problem}\nThe model server's last lines:\n{logs}") from problem


async def wait_for_langfuse(limit_seconds: float = 180) -> None:
    """Returns when Langfuse answers. Its image has no health check, so Docker cannot tell."""
    deadline = time.monotonic() + limit_seconds
    async with httpx.AsyncClient(base_url=LANGFUSE_URL, timeout=5) as http:
        while time.monotonic() < deadline:
            try:
                if (await http.get("/api/public/health")).status_code == 200:
                    return
            except httpx.HTTPError:
                pass  # It is still starting.
            await asyncio.sleep(2)
    raise GroupProblem("Langfuse did not answer in time")


async def ask_once(
    llm: httpx.AsyncClient, langfuse: httpx.AsyncClient, keys: tuple[str, str], subject: str
) -> dict[str, Any]:
    """
    Purpose:
        One question through the same code the copilot uses, with one made-up fact.

    Returns the time, the tokens, whether the text passed its check, and how many records Langfuse took and lost.
    Raises LlmUnavailable or LlmBadAnswer when the model gave no usable answer.
    """
    settings = load_llm_settings()
    source = FactSource("made_up", "1", "score")
    fact = Fact("score", "probability", 0.923, "the chance that the account is a mule account", source)
    topic = Topic("score", ("score",), ("a score of", "account", "given", "has", "scored", "the", "was"))
    sheet = FactSheet((fact,), frozenset({"score"}), (topic,))

    async def stored(_source: FactSource) -> Any:
        """The made-up record behind the fact."""
        return 0.923

    tracer = Tracer(LangfuseSink(langfuse, *keys), settings)
    tracer.start()
    started = time.perf_counter()
    try:
        text = await write_grounded(
            LlmClient(llm, settings), settings, load_prompt(PROMPT_NAME, PROMPT_VERSION), sheet, stored,
            subject=subject, tracer=tracer,
        )
    finally:
        await tracer.stop()
    return {
        "seconds": round(time.perf_counter() - started, 2), "passed_its_check": text.report.grounded,
        "records_sent": tracer.sent, "records_lost": tracer.lost,
    }


async def find_in_langfuse(http: httpx.AsyncClient, keys: tuple[str, str], subject: str) -> None:
    """Returns when the call with this subject can be read back. Raises GroupProblem when it does not appear."""
    deadline = time.monotonic() + LANGFUSE_SECONDS
    while time.monotonic() < deadline:
        answer = await http.get("/api/public/traces", params={"limit": 50}, auth=httpx.BasicAuth(*keys))
        answer.raise_for_status()
        if any((trace.get("metadata") or {}).get("subject") == subject for trace in answer.json()["data"]):
            return
        await asyncio.sleep(2)
    raise GroupProblem("the call was sent to Langfuse but cannot be read back")


async def try_the_servers(keys: tuple[str, str]) -> dict[str, Any]:
    """Steps 3 and 4: one question with Langfuse and one without it."""
    subject = f"preflight {datetime.now(timezone.utc).isoformat()}"
    async with (
        httpx.AsyncClient(base_url=LLM_URL) as llm,
        httpx.AsyncClient(base_url=LANGFUSE_URL, timeout=10) as langfuse,
    ):
        with_log = await ask_once(llm, langfuse, keys, subject)
        await find_in_langfuse(langfuse, keys, subject)
        await asyncio.to_thread(run, [*COMPOSE, "stop", "langfuse"])
        try:
            without_log = await ask_once(llm, langfuse, keys, "preflight without Langfuse")
        finally:
            await asyncio.to_thread(run, [*COMPOSE, "start", "langfuse"])
    if not (with_log["passed_its_check"] and without_log["passed_its_check"]):
        raise GroupProblem(f"the model answers, but its text does not pass the check: {with_log}, then {without_log}")
    if (with_log["records_sent"], without_log["records_lost"]) != (1, 1):
        raise GroupProblem(f"the records were not counted right: {with_log}, then {without_log}")
    return {"with_langfuse": with_log, "langfuse_stopped": without_log}


def try_the_jobs(database_url: str) -> dict[str, str]:
    """Step 5. Returns the state of each job after JOB_WATCH_SECONDS, and stops both. Raises when one had to restart."""
    run([sys.executable, "scripts/run_migrations.py"], environment={"DATABASE_URL": database_url, "PYTHONPATH": "."})
    run([*COMPOSE, "up", "-d", "--build", *JOBS], limit_seconds=START_SECONDS)
    try:
        time.sleep(JOB_WATCH_SECONDS)
        states = {}
        for job in JOBS:
            container = run([*COMPOSE, "ps", "-a", "-q", job]).strip()
            state = "{{.State.Status}} {{.RestartCount}}"
            states[job] = run(["docker", "inspect", "--format", state, container]).strip()
            if states[job] != "running 0":
                logs = run([*COMPOSE, "logs", "--tail", "30", "--no-color", job])
                raise GroupProblem(f"{job} does not keep running ({states[job]}):\n{logs}")
        return states
    finally:
        run([*COMPOSE, "stop", *JOBS])


async def start() -> None:
    """Everything the description at the top lists. Writes the report only when all of it worked."""
    # Imported here: laptop_run reads the settings of the whole project, which "stop" does not need.
    from scripts.laptop_run import database_url_on

    before, free_gb = prepare()
    values = read_env_file(ENV_PATH)
    start_servers()
    await wait_for_langfuse()
    questions = await try_the_servers((values["LANGFUSE_PUBLIC_KEY"], values["LANGFUSE_SECRET_KEY"]))
    after = read_graphics()
    memory = run(["docker", "stats", "--no-stream", "--format", "{{.Name}} {{.MemUsage}}"]).splitlines()
    report = {
        "written_at": datetime.now(timezone.utc).isoformat(), "machine": platform.node(),
        "model": load_llm_settings().model, "graphics_before": before, "graphics_after": after,
        "free_disk_gb_before": round(free_gb), "container_memory": memory, "questions": questions,
        "jobs": try_the_jobs(database_url_on("127.0.0.1")),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


def main() -> int:
    """Returns 0 when it worked, otherwise 1 with the reason as the last lines."""
    parser = argparse.ArgumentParser(description="The copilot's Docker group on the laptop")
    parser.add_argument("action", choices=["download", "start", "stop"])
    action = parser.parse_args().action
    if action == "stop":
        run([*COMPOSE, "stop", *SERVERS, *JOBS])
        return 0
    try:
        if action == "download":
            prepare()
        else:
            asyncio.run(start())
    except GroupProblem as problem:
        print(f"STOPPED: {problem}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
