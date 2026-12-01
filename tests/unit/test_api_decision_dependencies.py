# File: tests/unit/test_api_decision_dependencies.py
# Purpose: Proves the API creates its Redis client when feature logging is on or any bank scores, and not otherwise.
#          No Redis server is needed: creating the client does not connect.

import fastapi
import pytest

from api.main import init_decision_dependencies
from api.v1 import decision_scoring
from core.config import config


@pytest.mark.parametrize(
    ("logging_on", "bank_0_mode", "expect_client"),
    [
        (False, "unscored", False),
        (True, "unscored", True),
        (False, "rules_only", True),
        (False, "models_with_fallback", True),
    ],
)
def test_redis_client_is_created_when_needed(
    monkeypatch: pytest.MonkeyPatch, logging_on: bool, bank_0_mode: str, expect_client: bool
) -> None:
    """Feature logging or one scoring bank is enough; with neither, nothing is created."""
    monkeypatch.setattr(config, "decision_feature_logging_enabled", logging_on)
    monkeypatch.setattr(config, "dpip_participant_key", None)
    monkeypatch.setitem(decision_scoring.DECISION_SCORING_MODES, "bank_0", bank_0_mode)
    app = fastapi.FastAPI()

    init_decision_dependencies(app)

    assert hasattr(app.state, "redis_client") is expect_client
    assert hasattr(app.state, "decision_clock") is expect_client
