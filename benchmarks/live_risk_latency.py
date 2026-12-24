# File: benchmarks/live_risk_latency.py
# Purpose: Decision latency with and without live account risk running beside it, in one session (A-079 h).
"""
What this file does
    It runs the pre-registered decision benchmark (benchmarks/decision_latency.py, container, mock registry over HTTP,
    model scoring) twice: first alone, then while benchmarks/live_risk_load.py scores accounts on the same Postgres,
    Redis and Triton. Both results and the numbers of the load go into one new file. Older reports are not touched.

What decides
    The budgets of config/evaluation.yaml, on the run with the load. They are read by the benchmark and never changed
    here. The run without the load says whether a miss comes from live scoring or from the machine that day.

How to run
    py -3.12 -m benchmarks.live_risk_latency
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import orjson

from benchmarks.decision_latency import run_method_in_container
from benchmarks.live_risk_load import READY

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = REPO_ROOT / "reports" / "latency" / "level_23_live_account_risk.json"
#: How long the load may take to finish its last round and clean up.
LOAD_STOP_SECONDS = 120

__all__ = ["REPORT_PATH", "live_scoring_beside", "measure"]


@contextmanager
def live_scoring_beside(command: list[str] | None = None) -> Iterator[Callable[[], dict[str, Any]]]:
    """
    Purpose:
        Runs the live scoring load beside the code in the with block.

    Inputs:
        command: The load's command without --stats; tests pass their own.

    Returns:
        A function to call at the end of the block. It stops the load and returns its numbers.

    Side effects / errors:
        Starts a process and always ends it. Raises RuntimeError when the load did not start, or when it had stopped
        by itself before it was told to: a measurement without the load must not look like one with it.
    """
    program = command or [sys.executable, "-B", "-m", "benchmarks.live_risk_load"]
    with tempfile.TemporaryDirectory() as folder:
        stats = Path(folder) / "load.json"
        process = subprocess.Popen(
            [*program, "--stats", str(stats)], cwd=REPO_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )
        assert process.stdin is not None and process.stdout is not None
        try:
            for line in process.stdout:
                if line.strip() == READY:
                    break
            else:
                raise RuntimeError(f"live scoring did not start, exit code {process.wait()}")

            def finish() -> dict[str, Any]:
                """Stops the load and returns what it did."""
                if process.poll() is not None:
                    raise RuntimeError(f"live scoring stopped during the measurement, exit code {process.returncode}")
                assert process.stdin is not None
                process.stdin.close()
                if process.wait(timeout=LOAD_STOP_SECONDS) != 0:
                    raise RuntimeError(f"live scoring failed, exit code {process.returncode}")
                numbers = orjson.loads(stats.read_bytes())
                assert isinstance(numbers, dict)
                return numbers

            yield finish
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdout.close()


def measure(warmup: int | None, timed: int | None, runs: int | None) -> dict[str, Any]:
    """Both runs, one after the other, as one document. None means the pre-registered number of calls and runs."""
    started = datetime.now(timezone.utc)

    def benchmark() -> dict[str, Any]:
        """The Level 19 measurement, with the same options as reports/latency/level_19_decision_with_spans.json."""
        return run_method_in_container("http", "default", warmup=warmup, timed=timed, runs=runs, scoring="models")

    without = benchmark()
    with live_scoring_beside() as finish:
        beside = benchmark()
        load = finish()
    return {
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "without_live_scoring": without,
        "with_live_scoring": beside,
        "live_scoring_load": load,
    }


def main() -> int:
    """Measures, writes the report and says in one line per run whether the budgets hold. 1 when they do not."""
    parser = argparse.ArgumentParser(description="Decision latency with and without live account risk.")
    parser.add_argument("--output", type=Path, default=REPORT_PATH)
    parser.add_argument("--quick", action="store_true", help="2 warm-up and 5 measured calls, 1 run: a trial only.")
    args = parser.parse_args()
    document = measure(*((2, 5, 1) if args.quick else (None, None, None)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(orjson.dumps(document, option=orjson.OPT_INDENT_2) + b"\n")
    for name in ("without_live_scoring", "with_live_scoring"):
        result = document[name]
        medians = result["medians_of_run_p99_ms"]
        print(
            f"{name}: decision p99 {medians['decision']:.2f} ms, features p99 {medians['feature_compute']:.2f} ms, "
            f"passes {result['decision_passes'] and result['feature_passes']}"
        )
    print(f"live scoring: {document['live_scoring_load']['accounts_scored']} accounts scored meanwhile")
    beside = document["with_live_scoring"]
    return 0 if beside["decision_passes"] and beside["feature_passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
