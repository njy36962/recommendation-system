set shell := ["bash", "-euo", "pipefail", "-c"]
set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]
set dotenv-load

default: setup

# Install project dependencies.
setup:
    uv sync --locked

# Start Postgres (with pgvector) and RabbitMQ, and wait until both are healthy.
up:
    docker compose up -d --wait

# Stop everything and delete the volumes.
down:
    docker compose down -v

# Replay the registry feed onto the company-events queue.
publish:
    uv run python -m producer.publish

# Start the RabbitMQ consumer worker.
consumer:
    uv run python -m app.consumer

# Start the FastAPI recommendation service.
api:
    uv run uvicorn app.api:app --host 127.0.0.1 --port 8000

# Run unit and integration tests (requires Postgres).
test:
    uv run pytest -v

# Run unit tests only (no Docker required).
test-unit:
    uv run pytest tests/test_parser.py tests/test_api.py -v

# Run the ruff linter.
lint:
    uv run ruff check app eval tests

# Run the offline embedding model benchmark.
eval:
    uv run python -m eval.compare_models
