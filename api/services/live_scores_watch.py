# File: api/services/live_scores_watch.py
# Purpose: Reports in a metric when this API reads live scores that nobody writes (Level 24a).
"""
Runs only when both MONEY_TRACER_ENABLED and LIVE_ACCOUNT_RISK_ENABLED are on, because only the tracer reads live
scores. What the states mean and where they come from: features/live_scoring_status.py.
"""

import asyncio
from typing import Any

from prometheus_client import Gauge

from core.logging import get_logger
from features.live_scoring_status import read_live_scores_state

__all__ = ["LIVE_SCORES_UNAVAILABLE", "watch_live_scores"]

logger = get_logger(__name__)

#: How often the state is looked at. Prometheus asks every 15 seconds (infra/docker/prometheus.yml).
CHECK_EVERY_SECONDS = 10.0

LIVE_SCORES_UNAVAILABLE = Gauge(
    "ashfall_live_scores_unavailable",
    "1 when the money tracer of this API reads live scores but no live scoring job is writing them, otherwise 0",
    # The API runs as several processes. "max" makes the metric 1 as soon as one of them sees the problem.
    multiprocess_mode="max",
)


async def watch_live_scores(redis_client: Any) -> None:
    """
    Keeps the metric up to date until it is cancelled, and logs every change of the state once.
    The Redis read runs in a side thread, so a slow Redis cannot hold up payments.
    """
    last_state = None
    while True:
        state = await asyncio.to_thread(read_live_scores_state, redis_client)
        LIVE_SCORES_UNAVAILABLE.set(0 if state == "writing" else 1)
        if state != last_state:
            log = logger.info if state == "writing" else logger.warning
            log("live scores read by the money tracer", state=state)
            last_state = state
        await asyncio.sleep(CHECK_EVERY_SECONDS)
