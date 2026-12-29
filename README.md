# Company Recommendation System

Event-driven "Similar companies" backend for the OneCredit portal, built with RabbitMQ (`aio-pika`), PostgreSQL 16 + `pgvector` (`asyncpg`), `fastembed` (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`), and FastAPI.

See [DESIGN.md](DESIGN.md) for architecture decisions, data-quality handling, the bilingual vs. English-only model evaluation, and scaling notes.

## Prerequisites

- Docker (with Docker Compose)
- [uv](https://docs.astral.sh/uv/) (automatically provisions Python 3.14)
- [just](https://github.com/casey/just)

## Quick start

1. Install dependencies and start PostgreSQL (`pgvector`) and RabbitMQ:

```bash
just setup
just up
```

If ports `5432`, `5672`, or `15672` are in use on your machine, set `POSTGRES_PORT`, `RABBITMQ_PORT`, or `RABBITMQ_UI_PORT` in your shell or a local `.env` file before running `just up`. `docker compose`, `just publish`, `just consumer`, and `just api` all read the same variables.

2. Start the consumer (Terminal 1):

```bash
just consumer
```

On first run, `fastembed` downloads the quantized ONNX model (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`) once to its local cache.

3. Publish the synthetic registry feed (Terminal 2):

```bash
just publish
```

4. Start the FastAPI service (Terminal 2):

```bash
just api
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

## Example requests

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Similar companies for `SYN-001550` (default `limit=4`, range `1..50`):

```bash
curl "http://127.0.0.1:8000/companies/SYN-001550/similar?limit=4"
```

Struck-off company (`SYN-000186`, returns `status: "struck_off"`, a `notice`, and active alternatives):

```bash
curl "http://127.0.0.1:8000/companies/SYN-000186/similar?limit=4"
```

Single company profile:

```bash
curl http://127.0.0.1:8000/companies/SYN-001550
```

## Testing, linting, and evaluation

```bash
just test       # unit and Postgres/FastAPI integration tests (requires `just up`)
just test-unit  # fast unit tests only (no Docker required)
just lint       # ruff linter
just eval       # offline English-only vs. multilingual benchmark on data/feed.jsonl
just down       # stop containers and delete volumes
```

Run `just --list` to see all available recipes.

## Project structure

```text
.
├── app/
│   ├── api.py          # FastAPI service (/health, /companies/{reg}, /companies/{reg}/similar)
│   ├── config.py       # Environment configuration (pydantic-settings)
│   ├── consumer.py     # RabbitMQ consumer with transactional idempotency and DLQ persistence
│   ├── db.py           # asyncpg pool and pgvector schema initialization
│   ├── embeddings.py   # fastembed ONNX wrapper with LRU caching
│   └── parser.py       # Pure payload validation, timestamp parsing, and text cleanup
├── data/feed.jsonl     # 2,518 synthetic registry events for 2,000 companies
├── eval/
│   └── compare_models.py  # Offline comparison of bge-small-en-v1.5 vs multilingual MiniLM
├── producer/publish.py # Provided feed publisher
├── tests/              # Unit and integration test suites
├── DESIGN.md           # Design decisions, evaluation results, and 10x scaling notes
├── docker-compose.yml  # Postgres (pgvector) and RabbitMQ
└── Justfile            # Recipes: setup, up, down, publish, consumer, api, test, test-unit, lint, eval
```

## Environment variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `POSTGRES_HOST` | `localhost` | Postgres host |
| `POSTGRES_PORT` | `5432` | Postgres port |
| `POSTGRES_USER` | `postgres` | Postgres user |
| `POSTGRES_PASSWORD` | `postgres` | Postgres password |
| `POSTGRES_DB` | `companies` | Postgres database |
| `DATABASE_URL` | *(derived)* | Optional full Postgres DSN override |
| `RABBITMQ_HOST` | `localhost` | RabbitMQ host |
| `RABBITMQ_PORT` | `5672` | RabbitMQ AMQP port |
| `RABBITMQ_URL` | *(derived)* | Optional full AMQP URL override |
| `EMBEDDING_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | `fastembed` model name |
