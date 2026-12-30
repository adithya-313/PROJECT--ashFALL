"""
File: api/main.py
Purpose: The application entrypoint. Defines the FastAPI application instance and its core routes.
Connects: Gunicorn (infra/docker/gunicorn_conf.py) boots workers pointing at this module's `app` object.
          The logging module (core/logging.py) is initialised here at startup.
          The config module (core/config.py) provides runtime configuration.

Preserved from Level 1:
  default_response_class=ORJSONResponse is set on the FastAPI application.
  Every route returning a dictionary (like /health) is serialised using orjson
  for high-throughput, low-latency JSON handling.

Current endpoints:
  GET /health — returns a minimal JSON payload confirming the service is alive.
"""

import asyncio
import gc
from contextlib import asynccontextmanager

import asyncpg
import fastapi
from fastapi.responses import ORJSONResponse
from prometheus_fastapi_instrumentator import Instrumentator

from api.middleware.logging_middleware import RequestLoggingMiddleware
from api.middleware.request_id import RequestIDMiddleware
from api.models.health import HealthResponse
from api.services.live_scores_watch import watch_live_scores
from api.v1 import decision_scoring
from api.v1.bank_router import router as bank_router
from api.v1.console_case_router import router as console_case_router
from api.v1.console_copilot_router import router as console_copilot_router
from api.v1.console_ops_router import router as console_ops_router
from api.v1.console_router import router as console_router
from api.v1.console_trace_router import router as console_trace_router
from api.v1.decision_scoring import start_payment_scoring
from api.v1.errors import ApiError, handle_api_error, handle_bank_auth_error
from api.v1.request_auth import BankAuthError
from core.config import config
from core.gpu_monitor import poll_gpu_metrics
from core.logging import configure_logging, get_logger
from core.memory_monitor import spare_the_start_from_cleaning, watch_own_memory
from core.schema_check import require_migrated_database
from core.tracing import setup_tracing
from features.live_scoring_status import read_live_scores_state

# Initialise logging before the application begins serving requests.
# Module-level execution ensures logging is ready before any worker startup handlers execute.
configure_logging(config.log_level)

logger = get_logger(__name__)

# uvloop is a performance-only optimisation (Linux/macOS). The app must also
# start on Windows for local development, so the import is conditional.
# On Linux (Docker, CI, production) uvloop loads and is used as normal.
try:
    import uvloop

    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
except ModuleNotFoundError:
    logger.info("uvloop not available — using standard asyncio event loop (Windows or no uvloop installed)")


def init_decision_dependencies(app: fastapi.FastAPI) -> None:
    """
    Creates what the decision path reads from: the Redis client, the decision clock, the feature settings and
    the registry connection pool, and stores them on app.state.

    They are needed when shadow feature logging is on OR when any bank's scoring mode is not "unscored": a
    scored bank reads its watermarks, features and payee view from Redis. Otherwise nothing is created.
    Values already on app.state (set by tests) are kept.
    """
    scoring_banks = [bank for bank, mode in decision_scoring.DECISION_SCORING_MODES.items() if mode != "unscored"]
    if not config.decision_feature_logging_enabled and not scoring_banks:
        return

    import redis

    from core.event_clock import WallClock
    from features.account_keys import get_default_settings

    if not hasattr(app.state, "redis_client") or app.state.redis_client is None:
        app.state.redis_client = redis.Redis.from_url(config.redis_url)
    if not hasattr(app.state, "decision_clock") or app.state.decision_clock is None:
        app.state.decision_clock = WallClock()
    if not hasattr(app.state, "account_settings") or app.state.account_settings is None:
        app.state.account_settings = get_default_settings()
    if not hasattr(app.state, "registry_screener"):
        app.state.registry_screener = None
    # Registry screening needs a participant key. With one, ONE shared connection pool serves every decision.
    if config.dpip_participant_key is not None and getattr(app.state, "registry_gateway", None) is None:
        from features.registry_prefetch import create_registry_gateway

        app.state.registry_gateway = create_registry_gateway()
        logger.info("Registry connection pool initialized", base_url=app.state.registry_gateway.base_url)


def reads_live_scores() -> bool:
    """True when this API's money tracer uses the live account scores the pipeline should be writing."""
    return config.money_tracer_enabled and config.live_account_risk_enabled


def start_money_tracer(app: fastapi.FastAPI) -> asyncio.Task[None]:
    """
    Starts the money tracer in the background. It reads the account scores from Redis, so the client is created when
    no other part of the API needed one. A missing calibrator stops the start: see build_trace_desk.
    """
    from api.v1.bank_scope import load_known_banks
    from decisions.money_trace import load_trace_policy
    from decisions.trace_worker import build_trace_desk, trace_loop

    if getattr(app.state, "redis_client", None) is None:
        import redis

        app.state.redis_client = redis.Redis.from_url(config.redis_url)
    policy = load_trace_policy()
    desk = build_trace_desk(app.state.redis_client, policy, live_scores=config.live_account_risk_enabled)
    loop = trace_loop(app.state.db_pool, tuple(load_known_banks()), policy, desk, config.money_tracer_pause_seconds)
    return asyncio.create_task(loop)


@asynccontextmanager
async def lifespan(app: fastapi.FastAPI):
    """
    Lifespan context manager for the FastAPI application.
    Runs startup logic before the application begins accepting requests,
    and shutdown logic after it stops.
    """
    logger.info(
        "Worker started",
        environment=config.environment,
        log_level=config.log_level,
    )

    # Create the asyncpg connection pool
    pool = await asyncpg.create_pool(
        dsn=config.database_url,
        min_size=config.db_pool_min_size,
        max_size=config.db_pool_max_size,
    )
    # Store pool on app.state for dependency injection
    app.state.db_pool = pool
    # Refuse to serve on a database that lacks tables or columns this code needs, and say what to run.
    try:
        async with pool.acquire() as connection:
            await require_migrated_database(connection)
    except BaseException:
        await pool.close()
        raise
    logger.info("Database pool initialized", min_size=config.db_pool_min_size, max_size=config.db_pool_max_size)

    init_decision_dependencies(app)

    # Prepare the payment decision path. Every bank is "unscored" today, so this call does nothing new and
    # the API needs neither Triton nor the calibrator; a bank switched to the model path is proved here
    # (calibrator sha256, Triton address, one warm-up call) before any request is served (A-076 (d), (f)).
    await start_payment_scoring(app)

    # Start the GPU metrics background task. asyncio.create_task schedules it to run
    # concurrently alongside request handling. It exits on its own if nvidia-smi is absent.
    asyncio.create_task(poll_gpu_metrics())
    # The same for the memory of this process (core/memory_monitor.py).
    asyncio.create_task(watch_own_memory())

    tracer = start_money_tracer(app) if config.money_tracer_enabled else None
    # Only the tracer reads live scores, so only with both switches on can anything be missing.
    live_scores_watch = (
        asyncio.create_task(watch_live_scores(app.state.redis_client)) if reads_live_scores() else None
    )

    # Last step of the start: everything that stays for good is loaded by now.
    spare_the_start_from_cleaning()

    yield

    # Undo it, for a program that goes on without the API, such as a test.
    gc.unfreeze()
    if live_scores_watch is not None:
        live_scores_watch.cancel()
    if tracer is not None:
        tracer.cancel()

    # Cleanly close resources on shutdown
    # The payment scorer exists only when a bank runs models_with_fallback; its Triton client is optional state.
    payment_scorer = getattr(app.state, "payment_scorer", None)
    if payment_scorer is not None:
        await payment_scorer.close()
    registry_gateway = getattr(app.state, "registry_gateway", None)
    if registry_gateway is not None:
        await registry_gateway.aclose()
    if hasattr(app.state, "redis_client") and app.state.redis_client is not None:
        try:
            app.state.redis_client.close()
        except Exception:
            pass
    await pool.close()
    logger.info("Worker stopped")


# The FastAPI application instance.
# default_response_class=ORJSONResponse uses orjson for JSON serialisation across all routes.
app = fastapi.FastAPI(
    title="PROJECT-ashFALL",
    default_response_class=ORJSONResponse,
    lifespan=lifespan,
)

# Register request_id propagation middleware.
# Must be added first so request_id is in the contextvar before logging middleware runs.
app.add_middleware(RequestIDMiddleware)

# Register per-request access logging (path + status_code on every request).
# Added after RequestIDMiddleware so the request_id contextvar is already set when
# RequestLoggingMiddleware calls the logger.
app.add_middleware(RequestLoggingMiddleware)

# Wire up OpenTelemetry tracing. Must be called after app is created and before routes
# are registered so the FastAPI instrumentor can patch the routing layer.
setup_tracing(app)

# Wire up Prometheus metrics collection.
# instrument(app) hooks into every route so request count, duration, and
# error rate are tracked automatically — no per-route changes needed.
# expose(app) adds a GET /metrics endpoint that Prometheus scrapes on a schedule.
Instrumentator().instrument(app).expose(app)

# Register routers. Each router owns its own prefix (defined in the router file).
app.include_router(bank_router)


def include_console_routes(app: fastapi.FastAPI) -> None:
    """Mount the two console routers onto app.

    The console endpoints are unsigned and read every bank's data through RLS, so they must only ever run on a
    local machine; the Compose console profile (round 3) turns console_api_enabled on and binds the API to
    localhost. They are therefore gated behind config.console_api_enabled and never mounted in a normal
    deployment. Its two write routes (a case verdict, an approval) stay refused until config.console_writes_enabled
    is switched on as well.
    """
    # The normal API never mounts the console, so it must never hash model files or load xgboost: run the
    # startup check only here, where the console routes are actually being mounted.
    from api.v1 import console_explain

    console_explain.init_explanations()
    app.include_router(console_router)
    app.include_router(console_case_router)
    app.include_router(console_trace_router)
    app.include_router(console_ops_router)
    app.include_router(console_copilot_router)


# The demo console is gated: see include_console_routes and config.console_api_enabled.
if config.console_api_enabled:
    include_console_routes(app)

# Bank endpoints raise these two exceptions; the handlers turn both into the standard error body.
app.add_exception_handler(ApiError, handle_api_error)  # type: ignore[arg-type]
app.add_exception_handler(BankAuthError, handle_bank_auth_error)  # type: ignore[arg-type]


@app.get("/health", response_model=HealthResponse, response_model_exclude_none=True)
async def health_check(request: fastapi.Request) -> HealthResponse:
    """
    Returns a minimal JSON payload confirming the service is alive.

    When this API reads live account scores, live_scores says whether a pipeline writes them ("writing") or not
    (features/live_scoring_status.py). The answer stays 200 either way: payments are decided without live scores, so
    a missing pipeline must not make Docker or a load balancer take the API away. Otherwise the field is left out.

    Exercises the full HTTP stack (HTTP parser -> router -> response serialiser).
    Logs one structured JSON line per request with request_id attached.
    """
    logger.info("health check requested", endpoint="/health")
    live_scores = None
    if reads_live_scores():
        live_scores = await asyncio.to_thread(read_live_scores_state, request.app.state.redis_client)
    return HealthResponse(status="ok", environment=config.environment, live_scores=live_scores)


# Debug route for verifying the observability pipeline end-to-end.
# How to use: with ENVIRONMENT=development, call GET /debug/error.
# You should see a structured log line with an exception, a trace in Grafana/Tempo,
# and a 500 response. If the trace_id appears in both the log line and the Tempo trace,
# the correlation pipeline is working correctly.
# In any non-development environment this returns 403 so it is never exposed in staging/prod.
@app.get("/debug/error")
async def debug_error() -> None:
    if config.environment != "development":
        raise fastapi.HTTPException(status_code=403, detail="Not available outside development")
    raise ValueError("Deliberate test error — verifying observability pipeline")


@app.get("/debug/exception-test", include_in_schema=False)
async def exception_test() -> None:
    # This endpoint exists only to verify the observability loop:
    # the exception should appear in both the structured log (with request_id)
    # and in the Jaeger trace (with the same trace_id).
    # It is blocked in non-development environments.
    if config.environment != "development":
        raise fastapi.HTTPException(status_code=403, detail="Not available outside development")
    raise RuntimeError("Deliberate test exception — observability loop verification")
