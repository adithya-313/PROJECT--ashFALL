# File: showcase/level_24.py
# Purpose: Level 24 showcase: the live plant holds its budgets under load, and an operator can see why when it does not.
"""
WHAT: Part b (level_24_checks.py) has five checks. Four need the whole live plant with its model. FULL mode measures
them on the laptop and writes reports/showcase/level_24/laptop_evidence.json; QUICK mode judges that file again by the
same rules. The fifth reads the committed load report and its saved charts. Part u (level_24_u.py) opens the Ops page
and the account page in a real browser.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from showcase import level_24_checks as c
from showcase import level_24_u as u
from showcase.framework import CheckDefinition, CheckOutcome
from showcase.isolation import get_showcase_database_url
from showcase.level_22_u import find_missing_ui_tools
from showcase.preconditions import check_database

LEVEL_NUMBER = 24
LEVEL_TITLE = "Load proof and dashboards (SIMULATED)"
NEEDS_DATABASE = True

WHAT_YOU_SAW = (
    "Level 24's results are SIMULATED payments on one laptop. The API, its model, the pipeline, the money tracer and "
    "live scoring ran together. At the pace of a festival evening every decision came from the model and within the "
    "budget. A load far beyond the capacity moved the decisions to the rules, and afterwards the model took over "
    "again by itself. One payment on a silent topic still got its live score. When the model server was stopped, the "
    "rules answered and live scoring kept trying until it was back. The charts of the full load run are saved in "
    "reports/loadtest. The Ops page and the account page then showed the saved report and the stored scores in a real "
    "browser. In quick mode the first four results and the browser's come from evidence files."
)


async def find_missing_preconditions() -> list[str]:
    """
    Says what is missing before any check runs: Postgres, and for the browser checks Node and its packages. Whether
    the services of part b run is asked by the plant itself, because part u does not need them.
    """
    problem = await check_database(get_showcase_database_url(), "docker compose up -d postgres")
    return ([] if problem is None else [problem]) + find_missing_ui_tools()


def get_checks(quick: bool = False) -> list[CheckDefinition]:
    """Returns the checks of both parts. The checks look at the mode themselves."""
    del quick

    def d(
        name: str, kind: str, proves: str, run: Callable[[Any], Awaitable[CheckOutcome]], cause: str, where: str
    ) -> CheckDefinition:
        """Builds one check definition."""
        return CheckDefinition(
            name=name, kind=kind, proves=proves, run=run, likely_cause=cause, where_to_look=where, part="b"
        )

    return [
        d(
            "24-1 a short load with everything on",
            "normal",
            "At the festival peak and at twice that, with the pipeline, the tracer and live scoring running, every "
            "request is answered, the model makes at least 99 of 100 decisions, and p99 is within 100 ms.",
            c.plant_check("24-1"),
            "A part of the plant takes time or connections away from the decisions.",
            "reports/loadtest/level_24b_load.json (which configuration got slower), then Grafana, ashFALL live plant",
        ),
        d(
            "24-2 bursts, and a load beyond the capacity",
            "edge",
            "Bursts of 8, 16 and 32 lose no request. Far beyond the capacity decisions move to the rules, and "
            "afterwards the model makes them again without a restart. Replaces the KNOWN LIMIT of 19-4 (A-078).",
            c.plant_check("24-2"),
            "Connections to the registry or to the API are lost under load and not given back.",
            "features/registry_prefetch.py (RegistryCalls), infra/docker/gunicorn_conf.py (keepalive)",
        ),
        d(
            "24-3 one payment on a silent topic",
            "edge",
            "The payment gets a live score although no later message moves its partition's time forward.",
            c.plant_check("24-3"),
            "The idle rule is off, or it sees something waiting that is not there.",
            "features/idle_partitions.py, features/live_account_risk.py",
        ),
        d(
            "24-4 the model server stops under load",
            "negative",
            "Every decision is still answered, by the rules. Live scoring keeps trying, and both use the model again "
            "when it is back.",
            c.plant_check("24-4"),
            "An error of the model server ends a job or a request instead of being counted.",
            "decisions/payment_scorer.py (decide_payment), features/live_account_risk.py (run_live_account_risk)",
        ),
        d(
            "24-5 the full load report and its charts",
            "consistency",
            "Every configuration has its times and a peak that follows from its own steps, and all charts of the "
            "dashboard are saved with it.",
            c.check_report,
            "The report was made with another plan or budget, or its charts were not committed.",
            "benchmarks/load_run.py, benchmarks/load_charts.py, reports/loadtest",
        ),
        *u.get_checks(),
    ]
