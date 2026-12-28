# File: Dockerfile
# Purpose: Defines the container environment for the Python service.
# Connects: docker-compose.yml uses this file to build the 'api', 'outbox-relay',
#           and 'nationalsim' services.
#           The CMD here is what docker-compose runs when the container starts.

FROM python:3.11-slim

ARG INSTALL_CONSOLE=false

# Install wrk for HTTP benchmarking.
RUN apt-get update -q && apt-get install -y --no-install-recommends wrk && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first to allow Docker to cache the pip install layer.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Console-only dependencies (xgboost) are installed only when the console image is built.
COPY requirements-console.txt .
RUN if [ "$INSTALL_CONSOLE" = "true" ]; then pip install --no-cache-dir -r requirements-console.txt; fi

# Copy source and infrastructure files after pip install.
COPY api/ api/
COPY core/ core/
COPY infra/ infra/

# The nationalsim and api Compose services reuse this image and need their code and settings files.
# Copy only those two config files (nationalsim.yaml and bank_api.yaml), not the whole config/ folder.
COPY nationalsim/ nationalsim/
COPY config/nationalsim.yaml config/nationalsim.yaml
COPY config/bank_api.yaml config/bank_api.yaml

# The API imports the feature code (live account state, decision features, the decision feature log), so it ships in
# the image. Besides the code, copy only the four files that code reads from disk, not the whole config/ or data/:
# account feature settings, the run id length setting, the bank index mapping and the M1 feature schema.
COPY features/ features/
COPY config/account_features.yaml config/account_features.yaml
COPY config/interactive_runner.yaml config/interactive_runner.yaml
COPY config/bank_feed.yaml config/bank_feed.yaml
COPY data/schemas/feature_set_m1.yaml data/schemas/feature_set_m1.yaml

# The API decision path (Level 19) ships in the image too: the payment scorer, the calibrator loader, the rules
# fallback and the payee-risk store. Besides the code, copy only the config files that path reads from disk.
COPY decisions/ decisions/
COPY config/mule_payment_feature_order.yaml config/mule_payment_feature_order.yaml
COPY config/decision_thresholds.yaml config/decision_thresholds.yaml
COPY config/serving_limits.yaml config/serving_limits.yaml
COPY config/rules_tuned.yaml config/rules_tuned.yaml
COPY config/rules_baseline.yaml config/rules_baseline.yaml
COPY config/console_what_if_switches.yaml config/console_what_if_switches.yaml
# The console's action detail shows what each candidate action was priced from (decisions/action_config.py).
COPY config/decision_costs.yaml config/decision_costs.yaml
COPY config/legal_actions.yaml config/legal_actions.yaml
# The case queue route reads how many cases reviewers finish in a day from this file.
COPY config/case_queue.yaml config/case_queue.yaml
# The money tracer (Level 23) reads its hold rule and limits from here.
COPY config/money_tracer.yaml config/money_tracer.yaml
# The services compare these files with the database when they start and refuse to run when one was not applied
# (core/schema_check.py). They only read the names; applying them stays the operator's job.
COPY migrations/ migrations/


# PYTHONPATH=/app ensures "from core.config import config" and "api.main:app" resolve.
ENV PYTHONPATH=/app

# Port gunicorn binds to inside the container.
EXPOSE 8000

# Gunicorn boots reading config from infra/docker/gunicorn_conf.py targeting api.main:app
CMD ["gunicorn", "-c", "infra/docker/gunicorn_conf.py", "api.main:app"]
