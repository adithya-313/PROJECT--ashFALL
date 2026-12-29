# File: scripts/laptop_run.py
# Purpose: Runs on the author's laptop everything that cannot run elsewhere, and pushes the result (Level 24).
"""
Some results need the laptop: its Docker, its model files, its speed. This script does that work in one go, so nobody
has to copy commands or error texts by hand:

    py -3.12 scripts/laptop_run.py --stop-other-projects

Steps
    1. Check that the branch is right, that no tracked file is changed, and that git commits under the owner's name.
    2. Stop the containers of other projects, because they take memory and processor time from the measurement. They
       are started again at the end, and nothing is deleted. Without the option the run refuses to start beside them.
       "--keep medora" leaves one project on; its containers are then named in the report.
       Before a speed is measured, wait until the laptop is plugged in and its processor is free.
    3. Start the services and talk to each of them ten times.
    4. Run every command of COMMANDS, one after the other. A command that fails does not stop the others, because they
       take an hour together. When the output shows that a connection to Docker broke, the whole command is run again,
       up to ATTEMPTS times. Every attempt is written into the report. A wrong result is never tried again.
    5. Commit and push the results of the commands that passed, and the report. The files of a failed command stay on
       this computer, so half a result is never pushed.

The report (REPORT_PATH) holds the answers of step 3, the outcome of every command and the last lines of the failed.
Passwords, keys and secrets of the .env files are replaced by "***" first, because the report is pushed.

To use it for another task: change BRANCH and COMMANDS.
"""

import argparse
import asyncio
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import asyncpg
import httpx
import redis.asyncio as redis
from aiokafka import AIOKafkaProducer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.machine_state import fixed_work_ms, keep_awake, wait_until_calm  # noqa: E402
from core.config import config  # noqa: E402
from decisions.mule_account_model import account_model_feature_names  # noqa: E402
from features.day_close import TritonAccountScorer  # noqa: E402

BRANCH = "feature/console-round-4-model"
OWNER = "adithya-313"
#: What "docker inspect" is asked for: the project, "true" when stopping deletes it, "true" when a test started it.
#: Example of an answer: landauer|false|
OWNER_FACTS = (
    '{{index .Config.Labels "com.docker.compose.project"}}|{{.HostConfig.AutoRemove}}'
    '|{{index .Config.Labels "org.testcontainers"}}'
)
#: The name Docker Compose gives this project: the folder's name in small letters.
COMPOSE_PROJECT = REPO_ROOT.name.lower()
CONFIGURATIONS = ("decisions_alone", "with_pipeline_and_day_close", "with_tracer_and_live_scoring")
#: name of a command: (what Python runs, the files it writes and that are pushed when it passed)
COMMANDS: dict[str, tuple[list[str], list[str]]] = {
    "load in three configurations": (
        ["-m", "benchmarks.load_run"],
        ["reports/loadtest/level_24b_load.json",
         *(f"reports/loadtest/level_24b_{name}.{kind}" for name in CONFIGURATIONS for kind in ("json", "svg"))],
    ),
    "Level 24 part b": (
        ["-m", "showcase", "--level", "24", "--part", "b"],
        ["reports/showcase/level_24/laptop_evidence.json"],
    ),
    "Level 24 part u": (
        ["-m", "showcase", "--level", "24", "--part", "u"],
        ["reports/showcase/level_24/part_u/evidence.json"],
    ),
}
#: The command that judges the speed of single decisions.
SPEED_CHECK = "Level 24 part b"
#: Searches for a cause. They prove nothing, so they only run when --only names them or when SPEED_CHECK failed.
SEARCHES: dict[str, tuple[list[str], list[str]]] = {
    "slow decisions": (["-m", "benchmarks.slow_decisions"], ["reports/loadtest/level_24b_slow_decisions.json"]),
}
#: The commands that judge a time. Each of them only starts on a calm laptop (benchmarks/machine_state.py).
NEEDS_A_CALM_LAPTOP: tuple[str, ...] = ("load in three configurations", SPEED_CHECK, "slow decisions")
SERVICES = ["postgres", "redis", "redpanda", "triton", "nationalsim"]
REPORT_PATH = REPO_ROOT / "reports" / "loadtest" / "level_24b_laptop_run.txt"

TRIES = 10
MODEL_CONNECTIONS = 60
#: A service that needs longer than this for one small question would spoil every measurement.
SLOWEST_ACCEPTED_SECONDS = 1.0
LINES_OF_A_FAILURE = 60
#: The model server has to load its models first and has no health check in docker-compose.yml.
START_UP_SECONDS = 180.0
#: How often a command may be run when Docker's network failed it. On 27 December 2026 new connections from Windows to
#: Postgres, Redis, Kafka and the model server were each dropped or left without an answer now and then.
ATTEMPTS = 4
#: The words with which the libraries we use report a broken connection. An ordinary wrong result has none of them.
CONNECTION_ERRORS = (
    "Error: TimeoutError: Timeout reading from socket",
    "Error: HTTPConnectionClosed",
    "Error: ConnectionResetError",
    "Error: ConnectionDoesNotExistError",
    "Error: KafkaConnectionError",
    # Redpanda answered, but the new topic was not ready yet: the usual follow-up of a broken connection.
    "Error: UnknownTopicOrPartitionError",
    "Error: ConnectionError",
    "not reachable (TimeoutError)",
)
BROKEN_CONNECTION_NAMES = (
    "ConnectionResetError", "ConnectionDoesNotExistError", "KafkaConnectionError", "HTTPConnectionClosed",
    "redis.exceptions.TimeoutError", "redis.exceptions.ConnectionError",
)
#: Numbers these commands save while they work. Pushed only when the command failed, because then they hold the reason.
UNFINISHED = {
    "load in three configurations": "reports/loadtest/level_24b_load_unfinished.json",
    "Level 24 part b": "reports/showcase/level_24/laptop_numbers_unjudged.json",
    "slow decisions": "reports/loadtest/level_24b_slow_decisions.json",
}
#: Files that an earlier laptop run of another level left changed. They are not ours to push or to throw away, so the
#: check for changed files passes over them. The run of a later level fills this in.
LEFTOVERS: tuple[str, ...] = ()
SECRET_NAMES = ("PASSWORD", "SECRET", "KEY", "TOKEN", "SALT")

Probe = Callable[[str], Awaitable[None]]


class RunStopped(Exception):
    """The run cannot go on. The message says why, in words for the report."""


def hide_secrets(text: str, env_files: list[Path]) -> str:
    """
    Replaces the passwords, keys and secrets of the given .env files by ***, also inside longer words.

    A value counts as secret when its name contains a word of SECRET_NAMES, or when it is the password inside an
    address, as in postgresql://user:password@host. Other values, like the user name "postgres", stay readable.
    """
    secrets: set[str] = set()
    for env_file in env_files:
        if not env_file.is_file():
            continue
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, separator, value = line.partition("=")
            value = value.strip().strip("\"'")
            if not separator or not value or name.lstrip().startswith("#"):
                continue
            if any(word in name.upper() for word in SECRET_NAMES):
                secrets.add(value)
            if "://" in value and urlsplit(value).password:
                secrets.add(str(urlsplit(value).password))
    # The longest first, so that a secret which contains a shorter one is hidden completely.
    for secret in sorted(secrets, key=len, reverse=True):
        text = text.replace(secret, "***")
    return text


def git(*arguments: str) -> str:
    """Runs one git command and returns what it printed. A failure stops the run with git's own words."""
    done = subprocess.run(["git", *arguments], capture_output=True, text=True, cwd=REPO_ROOT)
    if done.returncode != 0:
        raise RunStopped(f"git {arguments[0]} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def docker(*arguments: str) -> str:
    """Runs one docker command and returns what it printed. A failure stops the run with docker's own words."""
    done = subprocess.run(["docker", *arguments], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode != 0:
        raise RunStopped(f"docker {arguments[0]} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def check_repository() -> None:
    """Refuses to start on another branch, with changed files, or when commits would carry another name."""
    if git("branch", "--show-current") != BRANCH:
        raise RunStopped(f"the branch must be {BRANCH}")
    # Untracked files, such as .design/, do not matter: only the files named above are ever committed. Those files
    # may be changed, because an earlier run that failed later on leaves them behind, and this run writes them again.
    # The files of UNFINISHED stay changed after a run that passed, because they are only pushed after a failure.
    written = [file for _, files in (COMMANDS | SEARCHES).values() for file in files]
    results = [f":(exclude){file}" for file in [*written, *UNFINISHED.values(), *LEFTOVERS]]
    changed = git("status", "--porcelain", "--untracked-files=no", "--", ".", *results)
    if changed:
        raise RunStopped(f"tracked files are changed, nothing was started:\n{changed}")
    if git("config", "user.name") != OWNER:
        raise RunStopped(f"git must commit as {OWNER}")


async def ask_postgres(host: str) -> None:
    """Logs in and asks one question."""
    connection = await asyncpg.connect(database_url_on(host), timeout=10)
    await connection.fetchval("SELECT 1")
    await connection.close()


async def ask_redis(host: str) -> None:
    """Sends a ping."""
    client = redis.Redis(host=host, port=6379)
    await client.ping()
    await client.aclose()


async def ask_triton(host: str) -> None:
    """Asks the model server whether its models are loaded."""
    await ask_web(f"http://{host}:8003/v2/health/ready")


async def ask_nationalsim(host: str) -> None:
    """Asks the mock registry whether it is up."""
    await ask_web(f"http://{host}:8080/health")


async def ask_web(url: str) -> None:
    """Fetches a page and raises an error unless the answer is a success."""
    async with httpx.AsyncClient(timeout=10) as client:
        (await client.get(url)).raise_for_status()


async def ask_kafka(host: str) -> None:
    """Connects as a sender, which makes Kafka list its topics."""
    producer = AIOKafkaProducer(bootstrap_servers=f"{host}:19092")
    try:
        await producer.start()
    finally:
        await producer.stop()


#: Postgres is asked on 127.0.0.1, because "localhost" timed out for it on this laptop on 26 December 2026. The other
#: services are asked on localhost, the address the showcases use for them.
PROBES: dict[str, tuple[Probe, str]] = {
    "postgres": (ask_postgres, "127.0.0.1"),
    "redis": (ask_redis, "localhost"),
    "triton": (ask_triton, "127.0.0.1"),
    "nationalsim": (ask_nationalsim, "localhost"),
    "kafka": (ask_kafka, "localhost"),
}


def database_url_on(host: str) -> str:
    """The database address of .env, reached through the given host instead of Docker's name for it."""
    return config.database_url.replace("@postgres:", f"@{host}:").replace("@localhost:", f"@{host}:")


async def probe_service(name: str, probe: Probe, host: str) -> tuple[bool, str]:
    """Asks one service TRIES times. Returns whether every answer came in time, and a line for the report."""
    good, slowest, problem = 0, 0.0, ""
    for _ in range(TRIES):
        started = time.perf_counter()
        try:
            await asyncio.wait_for(probe(host), timeout=10)
            good += 1
        except Exception as error:  # noqa: BLE001 - whatever goes wrong is the finding, and it is reported
            problem = type(error).__name__
        slowest = max(slowest, time.perf_counter() - started)
    healthy = good == TRIES and slowest < SLOWEST_ACCEPTED_SECONDS
    return healthy, f"{name:12} {host:10} {good}/{TRIES} answered, slowest {slowest * 1000:.0f} ms {problem}".rstrip()


async def wait_for_first_answer(probe: Probe, host: str, limit_seconds: float = START_UP_SECONDS) -> None:
    """Returns after the first answer, or when the time is up. The probe that follows then reports the failure."""
    deadline = time.monotonic() + limit_seconds
    while time.monotonic() < deadline:
        try:
            await asyncio.wait_for(probe(host), timeout=10)
            return
        except Exception:  # noqa: BLE001 - a service that is still starting fails in many ways
            await asyncio.sleep(1)


async def compare_model_server_addresses(report: list[str]) -> None:
    """
    Scores one row over MODEL_CONNECTIONS new connections per address, to see whether an address drops connections.
    Only 127.0.0.1, the address the project uses, has to be free of errors. "localhost" is measured for comparison.
    """
    row = [0.0] * len(account_model_feature_names())
    problems_by_host: dict[str, Counter[str]] = {}
    for host in ("localhost", "127.0.0.1"):
        problems_by_host[host] = Counter()
        for _ in range(MODEL_CONNECTIONS):
            try:
                await TritonAccountScorer(f"{host}:8003").score([row])
            except Exception as error:  # noqa: BLE001 - the kind of error is the finding
                problems_by_host[host][type(error).__name__] += 1
        failed = sum(problems_by_host[host].values())
        report.append(f"model server on {host}: {failed} of {MODEL_CONNECTIONS} failed {dict(problems_by_host[host])}")
        print(report[-1], flush=True)
    if problems_by_host["127.0.0.1"]:
        raise RunStopped("the model server drops connections on 127.0.0.1 too")


async def check_services(report: list[str]) -> None:
    """Probes every service and stops the run when one of them is not reliable."""
    unreliable = []
    for name, (probe, host) in PROBES.items():
        await wait_for_first_answer(probe, host)
        healthy, line = await probe_service(name, probe, host)
        report.append(line)
        print(line, flush=True)
        if not healthy:
            unreliable.append(name)
    if unreliable:
        raise RunStopped(f"not reliable: {', '.join(unreliable)}")


def broke_on_a_connection(output: str) -> bool:
    """
    True when every failed check of a command failed because of a connection to Docker.

    A showcase prints one line "Error: ..." or "not reachable" per failed check. If one of them is something else, for
    example "Error: ValueError: no lien was proposed", the result itself is wrong and running again would hide it.
    A command that is not a showcase, like the burst test, ends with the name of its error in the last line.
    """
    reasons = [line for line in output.splitlines() if line.strip().startswith("why:")]
    if not reasons:
        written_lines = [line for line in output.splitlines() if line.strip()]
        return bool(written_lines) and any(name in written_lines[-1].split(":")[0] for name in BROKEN_CONNECTION_NAMES)
    return all(any(error in line for error in CONNECTION_ERRORS) for line in reasons)


def containers_of_other_projects(keep: list[str]) -> tuple[list[str], list[str]]:
    """
    The running containers of other projects, in two lists: the ones to stop, and the ones that stay on.

    A container stays on in three cases: its name or its project contains a word of `keep` (capital letters do not
    matter), stopping would delete it (it was started with "--rm"), or a test that may still be running started it.
    Docker Compose writes the project's name on every container it starts.
    Example with keep ["medora"]: medora-postgres-1 stays on, landauer-gateway is stopped.
    """
    to_stop: list[str] = []
    stay_on: list[str] = []
    for name in docker("ps", "--format", "{{.Names}}").split():
        project, vanishes, from_a_test = docker("inspect", "--format", OWNER_FACTS, name).split("|")
        if project == COMPOSE_PROJECT:
            continue
        wanted = any(word.lower() in f"{name} {project}".lower() for word in keep)
        (stay_on if wanted or "true" in (vanishes, from_a_test) else to_stop).append(name)
    return to_stop, stay_on


@contextmanager
def other_projects_stopped(allowed: bool, keep: list[str], report: list[str]) -> Iterator[None]:
    """
    Stops the containers of other projects during the measurement and starts the same ones again afterwards.

    Why: they share the memory and the processor of Docker with us. On 27 December 2026 they held up to 1.9 of its 3.8
    GB and up to one and a half processor cores, so no time measured beside them says anything about this project.
    Nothing is deleted. `keep` names projects that must go on running; the report lists them, because they make the
    measured times worse and never better. Without `allowed` (--stop-other-projects) the run ends here
    and names them instead.
    """
    others, stay_on = containers_of_other_projects(keep)
    if others and not allowed:
        raise RunStopped(
            f"containers of other projects are running and would spoil the times: {', '.join(others)}. Start this "
            "script with --stop-other-projects; it stops them now and starts them again at the end. Add --keep NAME "
            "for a project that must go on running"
        )
    report.append(f"running beside the measurement: {', '.join(stay_on) or 'no container of another project'}")
    print(report[-1], flush=True)
    if others:
        report.append(f"stopped during the run: {', '.join(others)}")
        print(f"{report[-1]}. If this window is closed too early: docker start {' '.join(others)}", flush=True)
        docker("stop", *others)
    try:
        yield
    finally:
        if others:
            # A container that does not start again must not cost the results, which are pushed after this.
            try:
                docker("start", *others)
                report.append("started again: " + ", ".join(others))
            except RunStopped as stopped:
                report.append(f"{stopped}. To start them by hand: docker start {' '.join(others)}")
                print(report[-1], flush=True)


def describe_machine(environment: dict[str, str]) -> str:
    """The free memory of Windows and the memory of every container, because a full computer drops connections too."""
    commands = [["docker", "stats", "--no-stream", "--format", "{{.Name}} {{.MemUsage}} {{.CPUPerc}}"]]
    if platform.system() == "Windows":
        question = "$s = Get-CimInstance Win32_OperatingSystem; "
        answer = "'free memory: {0:N1} of {1:N1} GB' -f ($s.FreePhysicalMemory/1MB), ($s.TotalVisibleMemorySize/1MB)"
        commands.insert(0, ["powershell", "-NoProfile", "-Command", question + answer])
    lines = []
    for command in commands:
        done = subprocess.run(command, capture_output=True, env=environment, encoding="utf-8", errors="replace")
        lines.append((done.stdout or done.stderr).strip())
    return "\n".join(lines)


def run_with_attempts(name: str, command: list[str], environment: dict[str, str], report: list[str]) -> None:
    """Runs a command again while only Docker's network fails it. Every attempt stays in the report."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            run_step(f"{name}, attempt {attempt}", command, environment, report)
            return
        except RunStopped as stopped:
            report.append(describe_machine(environment))
            if attempt == ATTEMPTS or not broke_on_a_connection(str(stopped)):
                raise
            reasons = [line.strip() for line in str(stopped).splitlines() if line.strip().startswith("why:")]
            report.extend(reasons)
            print("a connection to Docker broke, trying again", flush=True)


def run_step(name: str, command: list[str], environment: dict[str, str], report: list[str]) -> None:
    """Runs one command, keeps its output out of the window, and stops the run with its last lines if it fails."""
    print(f"running: {name} ...", flush=True)
    started = time.monotonic()
    # stdin=DEVNULL: no command may see the keyboard. With one, the UI's test program (vitest) stays open after them
    # and waits for keys. On 28 December 2026 it did that here, and the run stood still until someone pressed "q".
    done = subprocess.run(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=REPO_ROOT,
        env=environment,
        encoding="utf-8", errors="replace",
    )
    minutes = (time.monotonic() - started) / 60
    outcome = "passed" if done.returncode == 0 else f"FAILED with exit code {done.returncode}"
    report.append(f"{name}: {outcome} after {minutes:.1f} minutes")
    print(report[-1], flush=True)
    if done.returncode != 0:
        last_lines = "\n".join(done.stdout.splitlines()[-LINES_OF_A_FAILURE:])
        raise RunStopped(f"{name} failed. Its last lines:\n{last_lines}")


def wait_for_a_calm_laptop(report: list[str]) -> None:
    """Waits, and notes in the report how the laptop was. Raises RunStopped when it did not become calm in time."""
    try:
        report.append(wait_until_calm())
    except TimeoutError as never_calm:
        raise RunStopped(f"not started, {never_calm}") from never_calm
    print(report[-1], flush=True)


def do_the_work(report: list[str], commands: dict[str, tuple[list[str], list[str]]]) -> list[str]:
    """
    Steps 3 and 4 of the description at the top. Returns the names of the commands that passed.
    Raises RunStopped when the services are not reliable, because then no command can say anything.
    """
    environment = {**os.environ, "PYTHONUTF8": "1", "TEST_DATABASE_URL": database_url_on("127.0.0.1")}
    # --wait returns once every service with a health check reports healthy.
    run_step(
        "start the services",
        ["docker", "compose", "--profile", "serving", "up", "-d", "--build", "--wait", *SERVICES],
        environment, report,
    )
    report.append(describe_machine(environment))
    asyncio.run(check_services(report))
    asyncio.run(compare_model_server_addresses(report))
    passed = []
    for name, (arguments, _) in commands.items():
        try:
            if name in NEEDS_A_CALM_LAPTOP:
                wait_for_a_calm_laptop(report)
            run_with_attempts(name, [sys.executable, "-B", *arguments], environment, report)
            passed.append(name)
        except RunStopped as stopped:
            report.append(str(stopped))
        # Compared with the number before it, this shows whether the laptop became slower meanwhile, for example hot.
        report.append(f"fixed work after {name}: {fixed_work_ms()} ms")
    return passed


def push_results(report: list[str], passed: list[str]) -> None:
    """Writes the report without secrets, commits it with the results of the passed commands, and pushes."""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    env_files = [REPO_ROOT / name for name in (".env", "envs/nationalsim.env", "envs/llm.env")]
    text = hide_secrets("\n".join(report) + "\n", env_files)
    REPORT_PATH.write_text(text, encoding="utf-8")
    results = [file for name in passed for file in (COMMANDS | SEARCHES)[name][1]]
    results += [file for name, file in UNFINISHED.items() if name not in passed and (REPO_ROOT / file).exists()]
    # "-f": reports/showcase is in .gitignore, because most files there change with every run. Evidence does not.
    git("add", "-f", str(REPORT_PATH.relative_to(REPO_ROOT)), *results)
    message = (
        f"Record the laptop results of: {', '.join(passed)}" if passed else "Record why the laptop run stopped"
    )
    git("commit", "-m", message)
    git("push", "origin", BRANCH)


def main() -> int:
    """Returns 0 when everything ran and was pushed, otherwise 1."""
    parser = argparse.ArgumentParser(description="Everything of this branch that needs the author's laptop")
    parser.add_argument(
        "--stop-other-projects", action="store_true",
        help="stop the containers of other projects during the run and start them again afterwards",
    )
    parser.add_argument(
        "--keep", action="append", default=[], metavar="NAME",
        help="a project whose containers must go on running, for example --keep medora; may be given more than once",
    )
    parser.add_argument(
        "--only", choices=[*COMMANDS, *SEARCHES], metavar="NAME",
        help=f"run one command instead of all: {', '.join([*COMMANDS, *SEARCHES])}",
    )
    given = parser.parse_args()
    commands = {given.only: (COMMANDS | SEARCHES)[given.only]} if given.only else COMMANDS
    try:
        check_repository()
    except RunStopped as stopped:
        print(f"STOPPED, nothing was run: {stopped}")
        return 1

    report = [f"commit {git('rev-parse', '--short', 'HEAD')} on {platform.platform()}"]
    passed: list[str] = []
    try:
        keep_awake()
        with other_projects_stopped(given.stop_other_projects, given.keep, report):
            passed = do_the_work(report, commands)
            # A speed check that failed is searched for its cause at once, so nobody has to start a second run for it.
            if SEARCHES and SPEED_CHECK in commands and SPEED_CHECK not in passed:
                passed += do_the_work(report, SEARCHES)
    except RunStopped as stopped:
        report.append(f"STOPPED: {stopped}")
    failed = [name for name in commands if name not in passed]
    report.append("FINISHED" if not failed else f"NOT DONE: {', '.join(failed)}")
    push_results(report, passed)
    print("Finished and pushed." if not failed else f"Pushed. Not done: {', '.join(failed)}. Nothing else to do here.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
