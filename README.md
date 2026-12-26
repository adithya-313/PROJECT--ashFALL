# PROJECT--ashFALL

PROJECT--ashFALL is a fraud detection system for bank payments. It decides every payment while the customer waits, and investigates suspicious ones afterwards. All its data is SIMULATED.

**How fast a decision is.** The budget is 100 ms for 99 of 100 decisions, measured inside the server (`config/evaluation.yaml`). Measured one after the other on the author's laptop, with the model, the feature step and the questions to the national registry: half of the decisions took less than 44 ms and 99 of 100 less than 68 ms (`reports/latency/level_19_decision_with_spans.json`). What the whole plant holds under load, with every part running, is in `reports/loadtest/level_24b_load.json`; `benchmarks/load_run.py` explains how it is measured.

## Hardware & Environment Prerequisites

### GPU Acceleration Requirement (Level 4.5 Prerequisite)
The system is targeted to operate on a single NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM, ~4–5GB usable) with 16GB system RAM.

Before executing or testing GPU-accelerated training and inference workloads (starting at Level 4.5), the host system and Docker daemon must be verified for GPU passthrough support using the provided verification script:

```bash
bash scripts/verify_gpu.sh
```

**Requirement**: `scripts/verify_gpu.sh` runs `docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi`. This script must exit with status code `0` and display the NVIDIA GPU information before attempting any Level 4.5 components.

## Local Development & Services

The application and supporting infrastructure run via Docker Compose:

- **api**: FastAPI ASGI application running under Gunicorn with Uvicorn workers and uvloop.
- **postgres**: PostgreSQL 15 with logical replication enabled (`wal_level=logical`).
- **redis**: Redis 7 (alpine) caching layer.
- **prometheus**: Metrics collection server scraping service endpoints.
- **grafana**: Observability dashboards pre-provisioned with the Prometheus datasource.

### Starting Services

```bash
docker compose up -d --wait postgres
python scripts/run_migrations.py   # with DATABASE_URL pointing at localhost, see .env.example
docker compose up -d
```

The API, the outbox relay and the live pipeline refuse to start on a database with missing migrations, and say so in
their log.

### Running the checks

Run the same checks as the CI jobs on your machine with `make check` (or `python scripts/check.py`; add `--no-docker` to skip the steps that need the running stack).
