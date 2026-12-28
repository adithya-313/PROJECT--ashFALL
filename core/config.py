"""
File: core/config.py
Purpose: Defines the application configuration schema and loads variables from the environment.
Connects: Used throughout the application (api/main.py, core/logging.py) whenever a
          configuration value is needed. Relies on pydantic-settings to validate types
          and require mandatory environment variables.

Required Fields:
  - database_url: Connection string for PostgreSQL (no default; fails loudly if missing).
  - redis_url: Connection string for Redis (no default; fails loudly if missing).

Note on WORKER_COUNT:
  The worker count is read directly in infra/docker/gunicorn_conf.py via os.environ.get()
  rather than through this class. This is because gunicorn reads its config file
  before the application is imported, so pydantic-settings has not run yet.
  WORKER_COUNT is documented in .env.example for visibility, but it does not
  appear here to avoid creating two sources of truth for the same variable.
"""

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppConfig(BaseSettings):
    """
    Defines the typed configuration schema for the application.

    pydantic-settings reads each attribute name as an environment variable name
    (case-insensitive). If the variable is present in the environment or in the
    .env file, its value overrides the default. If a required field lacks a default
    and is not present in the environment, pydantic-settings raises ValidationError.

    Attributes:
        environment: The deployment context — affects log labelling and can be
                     used to gate behaviour (e.g., more verbose errors in development).
        log_level: Controls which log messages are emitted. Only messages at this
                   severity or higher will appear in the log output.
        database_url: Mandatory PostgreSQL connection URI (no default).
        redis_url: Mandatory Redis connection URI (no default).
    """

    environment: str = "development"
    log_level: str = "INFO"
    database_url: str
    redis_url: str
    # Triton HTTP endpoint for the payment decision scorer. Optional: only required when a bank runs in
    # models_with_fallback mode. Read from TRITON_HTTP_URL.
    triton_http_url: str | None = None
    db_pool_min_size: int = 2
    db_pool_max_size: int = 10
    # OTLP endpoint for sending traces to Tempo. Override in .env for local dev outside Docker.
    otlp_endpoint: str = "http://tempo:4318/v1/traces"
    # Address of the Kafka-compatible broker (Redpanda). The default works for scripts run on the host machine, where
    # docker-compose publishes the broker on localhost:19092. Containers on the compose network should set
    # KAFKA_BOOTSTRAP_SERVERS=redpanda:9092 instead.
    kafka_bootstrap_servers: str = "localhost:19092"
    # The Kafka topic the outbox relay publishes transaction events to.
    kafka_outbox_topic: str = "transactions.created"
    # The Kafka topic the outbox relay publishes schema-2 UPI payment events to.
    kafka_upi_topic: str = "upi.payments"
    # Outbox relay tuning: how long to wait between checks when there is nothing to send, how many events to send
    # per round, and the longest wait between retries after a Kafka failure (the wait doubles up to this cap).
    relay_poll_interval_seconds: float = 1.0
    relay_batch_size: int = 100
    relay_max_backoff_seconds: float = 30.0
    # How many times a message that Kafka rejects for its own sake (for example because it is too large) is tried
    # before the relay parks it in the outbox_dead_letter table. Connection problems never count. Minimum 1.
    relay_max_attempts: int = Field(default=5, ge=1)
    # The port on which the relay serves its metrics (for Prometheus) inside the compose network.
    relay_metrics_port: int = 9108

    # Feature switches for later levels. They are only DECLARED here: nothing reads them yet. False means today's
    # behaviour, so leaving them unset changes nothing. Each is set by the environment variable with the same name in
    # upper case (for example ENABLE_MODEL_V2=true).
    enable_bank_integration_api: bool = False
    enable_model_v2: bool = False
    enable_gnn_ensemble: bool = False
    enable_research_agent_internet: bool = False
    decision_feature_logging_enabled: bool = False
    # Per-stage decision spans and feature_log.stage_times_ms (A-077). Off by default.
    decision_stage_spans_enabled: bool = False
    # The console API (/v1/console/...). Unsigned and reads every bank's data through RLS, so it must
    # only ever run on a local machine; the Compose console profile (round 3) turns this on and binds the API to
    # localhost. Off by default.
    console_api_enabled: bool = False
    # Lets the console decide cases and approve or reject actions. The console has no login, so anyone who can reach
    # it could then change a bank's data: for local use only, off by default. Reading is not affected by it.
    console_writes_enabled: bool = False
    # The money tracer (Level 23): a complaint starts a trace, and the API runs the traces and carries the hold
    # requests between the banks. Off by default; complaints are then stored exactly as before.
    money_tracer_enabled: bool = False
    # How long the tracer waits before it looks for new work again.
    money_tracer_pause_seconds: float = Field(default=1.0, gt=0)
    # Live account risk (Level 23c, A-079): scores accounts again as their events arrive, so a complaint in the middle
    # of the day does not wait for the day close. Only liens and cases read these scores, payment decisions never do.
    # Set it for the live pipeline (which writes the scores) and for the API (whose money tracer reads them).
    live_account_risk_enabled: bool = False
    # How long the live scoring waits before it looks for changed accounts again. The watermark it waits for moves in
    # whole seconds, so looking more often than once a second finds nothing new. 3 instead of 1 since the load
    # measurement of 27 December 2026 (A-082): with live scoring on, a short check at 8 decisions per second took
    # 104.8 ms (p99) where 100 are allowed. Decisions go first; a live score may be two seconds older.
    live_account_risk_pause_seconds: float = Field(default=3.0, gt=0)
    # Policy: how many live scores one account keeps. A trace looks for the score before its complaint, and by the time
    # it runs newer ones may exist, so one is not enough.
    live_account_risk_kept_scores: int = Field(default=20, ge=2)
    # How long one sign of life of the live scoring job lasts (features/live_scoring_status.py). The job renews it every
    # round and after every model answer; a round of 128 accounts took 4.5 seconds on the author's laptop.
    live_account_risk_heartbeat_seconds: int = Field(default=60, ge=5)
    # The live pipeline creates the daily partitions of feature_log ahead of time (features/feature_partitions.py).
    # Policy: a week, so a pipeline that stands still for some days does not break the decisions. At least 1, because a
    # day starts 5.5 hours earlier in India than in UTC.
    feature_partition_days_ahead: int = Field(default=7, ge=1)
    feature_partition_check_seconds: float = Field(default=3600.0, gt=0)
    # Where the live pipeline serves its lag metrics (features/live_lag.py), and how often it measures them. None (the
    # default) measures nothing. infra/docker/prometheus.yml expects port 9109.
    live_pipeline_metrics_port: int | None = None
    live_pipeline_lag_seconds: float = Field(default=5.0, gt=0)
    # Lets the watermark of a quiet Kafka partition move on without a new payment (Level 24a, issue 16-5), so the last
    # payment before a silence is seen at once. Read by scripts/run_live_bank_pipeline.py only. Off by default.
    idle_partition_advance_enabled: bool = False
    # How long the pipeline waits between two of those checks. The watermark moves in whole seconds, so checking more
    # often than once per second finds nothing new.
    idle_partition_check_seconds: float = Field(default=1.0, gt=0)
    # Policy decision: a local demo console; keeps a click-happy user from flooding the model server.
    console_what_if_per_minute: int = 60

    # Bank HMAC request signing secrets (Level 14b). Stored securely as SecretStr
    # so they are never printed, logged, or serialized to JSON in plain text.
    bank_signing_secret_bank_0: SecretStr | None = None
    bank_signing_secret_bank_1: SecretStr | None = None
    bank_signing_secret_bank_2: SecretStr | None = None

    # Shared secret key DPIP gives each participating bank (architect decision 9c);
    # a bank without it cannot screen, so its registry features are unknown.
    dpip_participant_key: SecretStr | None = None

    # SettingsConfigDict tells pydantic-settings where to look for values.
    # env_file=".env" reads variables from a .env file if it exists.
    # extra="ignore" means unknown variables in .env do not cause validation errors.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


def get_config() -> AppConfig:
    """
    Instantiates and validates the application configuration from the environment.

    Returns:
        AppConfig: A fully-validated configuration object. pydantic-settings will
                   raise a ValidationError at startup if a required variable is
                   missing or has the wrong type — failing fast is intentional.

    Why a factory function:
        This factory is the single place where AppConfig is constructed. If we
        later add caching (via functools.lru_cache) or dependency injection
        (via FastAPI's Depends), we change only this function — all consumers
        remain unchanged.
    """
    return AppConfig()  # type: ignore[call-arg]  # pydantic-settings reads fields from env


# Module-level singleton: imported by name in other modules.
# Constructed once at import time, which happens once per gunicorn worker process.
config = get_config()
