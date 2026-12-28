# File: features/live_scoring_status.py
# Purpose: Makes it visible when the API reads live scores that nobody writes (Level 24a).
"""
Live account risk needs one switch set in two places: the pipeline writes the scores, the API reads them. If only the
API has it, every lien and case silently uses yesterday's score or none.

So the pipeline leaves a sign of life in Redis, a heartbeat, while it scores. The key removes itself after a while.
The API looks for it: GET /health shows the state, and the metric ashfall_live_scores_unavailable turns to 1.

States:
    writing      the pipeline scores accounts
    model_down   the pipeline runs, but the model server gives it no answer
    missing      no pipeline with live scoring has shown itself lately. Usually the switch is not set there
    unknown      Redis did not answer
"""

from typing import Any, Literal

from redis.exceptions import RedisError

__all__ = ["HEARTBEAT_KEY", "LiveScoresState", "note_live_scoring", "read_live_scores_state"]

LiveScoresState = Literal["writing", "model_down", "missing", "unknown"]

#: One key for the whole plant, like the shared watermarks: one Redis database serves one pipeline.
HEARTBEAT_KEY = "ashfall:live_scoring:heartbeat"


def note_live_scoring(
    redis_client: Any, state: Literal["writing", "model_down"], keep_seconds: int
) -> None:
    """
    Leaves the sign of life. It vanishes keep_seconds later unless it is written again.
    keep_seconds comes from live_account_risk_heartbeat_seconds in core/config.py.
    """
    redis_client.set(HEARTBEAT_KEY, state, ex=keep_seconds)


def read_live_scores_state(redis_client: Any) -> LiveScoresState:
    """
    Reads the sign of life. A Redis error becomes "unknown" and not an exception: this only reports on the system, and
    a report must not break the health check it is part of. A word this file does not know raises ValueError.
    """
    try:
        stored = redis_client.get(HEARTBEAT_KEY)
    except RedisError:
        return "unknown"
    if stored is None:
        return "missing"
    state = stored.decode() if isinstance(stored, bytes) else str(stored)
    if state == "writing":
        return "writing"
    if state == "model_down":
        return "model_down"
    raise ValueError(f"unknown live scoring state in Redis: {state!r}")
