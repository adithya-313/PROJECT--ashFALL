# File: tests/unit/test_decision_metrics.py
# Purpose: Level 24b: decisions are counted by how they were made, and /metrics adds up all processes of the API.

import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.responses import ORJSONResponse
from prometheus_client import REGISTRY

from api.services.decision_metrics import DECISION_SECONDS, note_decision
from benchmarks.decision_latency import load_latency_budget

REPO_ROOT = Path(__file__).resolve().parents[2]


def counted(bank: str, path: str, reason: str) -> float:
    labels = {"bank": bank, "path": path, "reason": reason}
    return REGISTRY.get_sample_value("ashfall_decisions_total", labels) or 0.0


@pytest.mark.parametrize(
    ("answer", "path", "reason"),
    [
        ({"decision": "allow", "decision_path": "model"}, "model", "none"),
        ({"decision": "allow", "decision_path": "rules", "fallback_reason": "overload"}, "rules", "overload"),
        ({"decision": "unscored"}, "unscored", "none"),
    ],
)
def test_a_decision_is_counted_the_way_the_bank_was_told(answer: dict[str, str], path: str, reason: str) -> None:
    before = counted("bank_9", path, reason)
    seconds = REGISTRY.get_sample_value("ashfall_decision_seconds_sum", {"bank": "bank_9"}) or 0.0
    note_decision("bank_9", ORJSONResponse(answer), started=time.perf_counter() - 0.05)
    assert counted("bank_9", path, reason) == before + 1
    after = REGISTRY.get_sample_value("ashfall_decision_seconds_sum", {"bank": "bank_9"})
    assert after is not None and 0.05 <= after - seconds < 0.5


def test_the_share_within_the_budget_can_be_read_exactly() -> None:
    """A histogram only knows its edges, so the budget has to be one of them."""
    assert load_latency_budget()["max_ms"] / 1000 in DECISION_SECONDS._upper_bounds


@pytest.mark.skipif(sys.platform == "win32", reason="gunicorn, the server of the container, does not run on Windows")
def test_the_metrics_page_adds_up_every_process(tmp_path: Path) -> None:
    """The real gunicorn settings with three workers and a tiny application that counts its own requests."""
    (tmp_path / "tiny_app.py").write_text(
        "import os\n"
        "from fastapi import FastAPI\n"
        "from prometheus_client import Counter\n"
        "from prometheus_fastapi_instrumentator import Instrumentator\n"
        "HITS = Counter('tiny_hits', 'hits')\n"
        "app = FastAPI()\n"
        "Instrumentator().instrument(app).expose(app)\n"
        "@app.get('/hit')\n"
        "async def hit():\n"
        "    HITS.inc()\n"
        "    return os.getpid()\n",
        encoding="utf-8",
    )
    with socket.create_server(("127.0.0.1", 0)) as probe:
        port = probe.getsockname()[1]
    environment = {
        **os.environ, "WORKER_COUNT": "3", "PROMETHEUS_MULTIPROC_DIR": str(tmp_path / "metrics"),
        "PYTHONPATH": f"{tmp_path}{os.pathsep}{REPO_ROOT}",
    }
    settings = str(REPO_ROOT / "infra" / "docker" / "gunicorn_conf.py")
    server = subprocess.Popen(
        [sys.executable, "-m", "gunicorn", "-c", settings, "--bind", f"127.0.0.1:{port}", "tiny_app:app"],
        cwd=tmp_path, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    def get(path: str) -> str:
        # A new connection each time, so that the system hands the requests to different workers.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as response:
            return str(response.read().decode())

    try:
        for _ in range(100):
            try:
                get("/hit")
                break
            except OSError:
                time.sleep(0.1)
        # The system chooses the worker, and an idle machine may choose the same one again and again. So many requests
        # come at the same time, for as long as it takes until a second worker had to help.
        workers: set[str] = set()
        hits = 1  # the one that was answered while the server started
        deadline = time.monotonic() + 60
        with ThreadPoolExecutor(max_workers=16) as callers:
            while len(workers) < 2 and time.monotonic() < deadline:
                workers |= set(callers.map(get, ["/hit"] * 48))
                hits += 48
        assert len(workers) > 1, "only one process answered, so this test proves nothing"
        pages = [get("/metrics") for _ in range(10)]
        assert {re.search(r"^tiny_hits_total (\S+)", page, re.M).group(1) for page in pages} == {f"{hits}.0"}  # type: ignore[union-attr]
    finally:
        server.terminate()
        server.wait(timeout=20)
