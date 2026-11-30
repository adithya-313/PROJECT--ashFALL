from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import fastapi

from core.config import config
from core.logging import get_logger
from decisions.payment_calibration import PaymentCalibrator, load_payment_calibrator
from decisions.payment_scorer import (
    PaymentScorer,
    load_decision_scoring_modes,
    load_payment_serving_settings,
)

logger = get_logger(__name__)


#: The per-bank switch, read once when the module loads (the same pattern as POLICY in api/v1/models.py).
#: config/bank_api.yaml is baked into the image and a decision must never pay for a config file read on
#: its latency budget; changing a bank's mode therefore takes an API restart, like every other setting.
DECISION_SCORING_MODES: dict[str, str] = load_decision_scoring_modes()


async def start_payment_scoring(app: fastapi.FastAPI) -> None:
    """
    WHAT: Starts the payment scorer for this process when at least one bank runs models_with_fallback.

    WHY: The scorer owns the process's one Triton HTTP client, so it must be built inside the running
    event loop and stored once on app.state. Building it also proves the model's inputs at start-up:
    the calibrator file matches the shipped sha256, TRITON_HTTP_URL is set, and the first (slow) call is
    paid here rather than on a customer's decision (A-076 (d)).

    Args:
        app: The FastAPI application; the scorer and calibrator are stored on app.state for the routes.

    Key steps:
        1. Collect the banks that run models_with_fallback; with none, log and return without touching
           Triton, the calibrator or the model files.
        2. Refuse to start when TRITON_HTTP_URL is not set, naming every affected bank.
        3. Load the shipped calibrator and refuse to start when it is missing or its sha256 differs,
           naming every affected bank and the reason.
        4. Build one PaymentScorer with the latency limits enforced (the live API path) and make one
           warm-up call without the deadline.
        5. Store the scorer and calibrator on app.state; the lifespan closes the client on shutdown.

    Raises:
        RuntimeError: If a bank runs models_with_fallback and TRITON_HTTP_URL is not set.
        FileNotFoundError: If the calibrator file the config names does not exist.
        ValueError: If the calibrator's sha256 does not match the config, or the calibrator file is not a
            valid calibrator.
        tritonclient.utils.InferenceServerException: If the warm-up call is answered with an error.
        aiohttp.ClientConnectionError: If Triton cannot be reached for the warm-up call.
    """
    model_banks = sorted(bank for bank, mode in DECISION_SCORING_MODES.items() if mode == "models_with_fallback")
    if not model_banks:
        logger.info("No bank runs models_with_fallback; the payment scorer is not started")
        return

    triton_http_url = config.triton_http_url
    if triton_http_url is None:
        for bank in model_banks:
            logger.error("TRITON_HTTP_URL is not set; the API cannot score payments for this bank", bank=bank)
        raise RuntimeError(
            "TRITON_HTTP_URL must be set when a bank runs models_with_fallback: " + ", ".join(model_banks)
        )

    settings = load_payment_serving_settings()
    calibrator: PaymentCalibrator
    try:
        calibrator = load_payment_calibrator(Path(settings.calibrator_path), settings.calibrator_sha256)
    except (FileNotFoundError, ValueError) as error:
        # The model and its calibrator are one shipped artifact (A-076 (f)); without it the API could only
        # report a calibrated score it never computed, so start-up must stop here.
        for bank in model_banks:
            logger.error("Payment calibrator unavailable; the API will not start", bank=bank, reason=str(error))
        raise

    scorer = PaymentScorer(
        replace(settings, triton_http_url=triton_http_url),
        enforce_latency_limits=True,
    )
    # A-076 (d): the first Triton HTTP call measured 97.854 ms on a new connection, so the API pays it once
    # here. A warm-up that fails is left to abort start-up: a model path that cannot reach Triton must not
    # pretend to serve decisions.
    await scorer.warm_up()

    app.state.payment_scorer = scorer
    app.state.payment_calibrator = calibrator
    logger.info("Payment scorer started", banks=model_banks, triton_http_url=triton_http_url)
