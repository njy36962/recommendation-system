# Design notes

## Architecture

The system has two Python 3.14 processes backed by PostgreSQL 16 (with pgvector) and RabbitMQ:

1. `app/consumer.py` reads events from the `company-events` queue using `aio-pika`, validates and normalizes each payload, embeds the company's description locally on CPU with `fastembed` (`onnxruntime`), and writes to Postgres via `asyncpg`.
2. `app/api.py` is a FastAPI service that reads precomputed vectors from Postgres and runs nearest-neighbor search in pgvector. It never loads the embedding model, so startup is instant and requests stay fast.

We chose `asyncpg` over `psycopg` async mode because `uvicorn` on Windows defaults to `ProactorEventLoop`, which `psycopg` async rejects. `asyncpg` works natively across Windows, macOS, and Linux, and pairs cleanly with `pgvector.asyncpg.register_vector`.

## Schema and indexing

All database state lives in three tables initialized idempotently by `app/db.py`:

- `companies`: keyed by normalized `registration_number` (`strip().upper()`). Stores display fields (`company_name`, `nature_of_business`, `state`, `industry`), `status` (`active` or `struck_off`), source `updated_at` in UTC, `embedding vector(384)`, `embedded_text_hash`, `embedding_source`, and `embedding_model`.
- `processed_messages`: keyed by AMQP `message_id` (falling back to SHA-256 of the raw body). Checked before parsing and inserted inside the same transaction as the company write, so exact duplicates (68 in the feed) and full `publish` replays are skipped in O(1) without touching the embedding model.
- `dead_letter_events`: stores malformed or invalid payloads (`message_id UNIQUE`, `raw_payload`, `error_reason`, `received_at`) so upstream data bugs stay inspectable via SQL.

Similarity search uses a single-table partial HNSW cosine index:

```sql
CREATE INDEX idx_companies_embedding_hnsw
    ON companies USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE status = 'active' AND embedding IS NOT NULL;
```

Putting `status = 'active'` in the partial index keeps struck-off companies out of the vector graph. Queries run as a single zero-JOIN scan ordered by cosine distance (`<=>`), excluding the target company itself.

Storing `embedded_text_hash` lets the consumer skip ONNX inference when an update only changes non-description fields (such as `companyName` or `state`) or repeats the same description with a newer timestamp. Inside the consumer process, an LRU cache on the embedder also avoids recomputing vectors for shared descriptions across companies.

## Handling the registry feed and assumptions

Inspecting all 2,518 lines of `data/feed.jsonl` surfaced several upstream failure modes. We made explicit calls for each:

- Queue ownership: `producer/publish.py` declares `company-events` as `durable=True` with no extra arguments. Declaring a RabbitMQ dead-letter exchange (`x-dead-letter-exchange`) on the same queue raises `PRECONDITION_FAILED`. The consumer declares the queue with matching arguments, writes bad payloads to `dead_letter_events`, and acks them so they never block or loop the queue. Transient DB or network errors call `nack(requeue=True)` after a short backoff.
- Poison messages: 37 lines in the feed are invalid (5 truncated JSON strings, 6 literal `null` values, 7 missing `registrationNumber`, 3 integer `registrationNumber` values `64`/`119`/`1756`, 7 missing `updatedAt` with `"Unknown"` names, 5 `company-upserted` events without `data`, and 4 where `data` is a flat string). Because all 6 `null` lines hash to the same `message_id`, 32 unique rows land in `dead_letter_events`, and none overwrite valid rows in `companies`. Extra top-level keys (`source`, `ingestedBy`) are ignored.
- Out-of-order updates and timestamps: 66 events arrive after a newer event for the same company (for example, `SYN-000675` receives a `14:49` event after a `20:38` event). Upserts guard with `WHERE companies.updated_at <= EXCLUDED.updated_at` so stale messages are recorded as `stale_ignored` and never overwrite fresher state. `updatedAt` appears in four formats: ISO `+08:00`, UTC `Z`, Unix epoch milliseconds (30 events), and timezone-naive ISO strings (14 events). We assume naive timestamps represent Malaysia time (`UTC+8`), because comparing them against adjacent `+08:00` events for the same companies shows 1-minute increments in MYT rather than 8-hour jumps.
- Normalization and spam text: 49 companies appear with lowercase or padded registration numbers (`syn-001988`, `SYN-001497`). Normalizing to `strip().upper()` prevents duplicate rows that would otherwise recommend a company to itself. `state` is normalized to Title Case. Seven records repeat the same description roughly 60 times (up to 3,359 characters); `clean_business_text` collapses repeated phrases before storage and caps text at 1,000 characters.
- Missing business descriptions: 39 active companies have a `null` or blank `natureOfBusiness` in their latest state. To satisfy "no lost companies" while keeping the other 98% of vectors pure, the consumer embeds `natureOfBusiness` directly when present, and falls back to `"{industry}: {companyName}"` (or `companyName` alone when `industry` is also null), tagging the row with `embedding_source = 'fallback'`.
- Struck-off companies: 8 companies receive `company-struck-off` events with no `data` payload. We soft-delete them (`status = 'struck_off'`) rather than hard-deleting, which preserves out-of-order safety if an older upsert arrives later. They are excluded from other companies' recommendations. If a user opens a struck-off company's page directly, `GET /companies/{reg}/similar` returns `status: "struck_off"`, a short `notice` explaining that the company was removed from recommendations, and active similar companies computed from its last known profile (or an empty list if a tombstone arrived without any prior upsert).

## Model choice and evaluation

The README mockup used `BAAI/bge-small-en-v1.5`, an English-only model. In that mockup, the fourth recommendation for `SYN-001550` (`Sinar Teguh Bakery Sdn. Bhd.`, Food & Beverage, `"Operating cafes and coffee shops in the Klang Valley"`) is `Pacific Everbright Logistik PLT` (Logistics, `"Penghantaran bungkusan ke seluruh the Klang Valley"`). Because the English model cannot parse the Malay phrase for parcel delivery, it matches on `"the Klang Valley"`.

We chose `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` via `fastembed` (384 dimensions, quantized ONNX, Apache-2.0, ungated). It handles 50+ languages including Malay (`ms`), runs on CPU without a PyTorch dependency, and was trained for symmetric sentence similarity without query/passage prefix rules.

Running `just eval` (`uv run python -m eval.compare_models`) against all 1,992 cleaned active companies from `data/feed.jsonl` (evaluating same-industry Precision@4 on companies with a non-null `industry`, using a keyword heuristic to split English and Malay descriptions):

| Model                                   | P@4 Overall | P@4 English | P@4 Malay | Cross-lingual same-industry @4 | Cross-lingual wrong-industry @4 | Unique-text CPU embed time |
| :-------------------------------------- | ----------: | ----------: | --------: | -----------------------------: | ------------------------------: | -------------------------: |
| `BAAI/bge-small-en-v1.5`                |       99.0% |       99.2% |     98.5% |                           1.7% |                            0.6% |                      0.55s |
| `paraphrase-multilingual-MiniLM-L12-v2` |       99.7% |       99.6% |     99.9% |                           3.9% |                            0.1% |                      0.51s |

Side-by-side top-4 for `SYN-001550` (`Operating cafes and coffee shops in the Klang Valley`):

- `BAAI/bge-small-en-v1.5`:
  1. `1.0000` `SYN-000539` Seri Sejahtera Food Sdn. Bhd. (Food & Beverage)
  2. `0.8336` `SYN-001650` Everbright Pacific Food Sdn. Bhd. (Food & Beverage, Malay)
  3. `0.8336` `SYN-000263` Gemilang Delima Food Sdn. Bhd. (Food & Beverage, Malay)
  4. `0.8301` `SYN-000831` Pacific Everbright Logistik PLT (Logistics, Malay)
- `paraphrase-multilingual-MiniLM-L12-v2`:
  1. `1.0000` `SYN-000539` Seri Sejahtera Food Sdn. Bhd. (Food & Beverage)
  2. `0.9497` `SYN-000263` Gemilang Delima Food Sdn. Bhd. (Food & Beverage, Malay)
  3. `0.9497` `SYN-001650` Everbright Pacific Food Sdn. Bhd. (Food & Beverage, Malay)
  4. `0.8618` `SYN-000463` Sinar Unity Kopi PLT (Food & Beverage, `"Operating cafes and coffee shops in Kuantan"`)

The multilingual model separates true Malay coffee shops (`0.9497`) from unrelated Klang Valley logistics (`< 0.86`), drops cross-lingual wrong-industry leakage by 6x (0.6% to 0.1%), improves Malay Precision@4 from 98.5% to 99.9%, and runs slightly faster on CPU (0.51s vs 0.55s).

Limitation of this evaluation: the synthetic dataset repeats a relatively small pool of ~178 description templates, so baseline Precision@4 is already high (99.0%). On real SSM data with messy, free-form descriptions in English, Bahasa Melayu, and Manglish, the gap between English-only and multilingual models would be much larger.

## Scaling to 10x volume

At 10x scale (~20,000 companies, ~25,000 events), this single-node Postgres + pgvector setup still fits comfortably in memory (20k x 384 float32 vectors is ~30 MB raw, under ~100 MB with HNSW overhead). Beyond 10x toward 100x+ (200k to 2M companies) and heavier write throughput:

- Consumer batching and horizontal workers: collect messages into micro-batches (e.g., 32 to 64 messages or 200 ms flush window), call `embed_batch` once per batch, and write with `executemany` / `UNNEST` upserts. Run multiple stateless consumer replicas reading from `company-events` (the `WHERE companies.updated_at <= EXCLUDED.updated_at` guard already makes concurrent writers safe).
- Embedding service separation: if model size grows (for example, `bge-m3` or `Qwen3-Embedding`), move inference behind a dedicated ONNX/TEI service so consumer workers stay lightweight and scale independently.
- Postgres and pgvector tuning: tune HNSW parameters (`m`, `ef_construction`, query-time `hnsw.ef_search`) against recall benchmarks, enable `hnsw.iterative_scan = relaxed_order` (available in pgvector 0.8+) if adding optional query filters like `state` or `industry`, add PgBouncer in transaction-pooling mode in front of Postgres, and route read-heavy portal traffic to a read replica.
- Zero-downtime model upgrades: move vectors into a separate `company_embeddings(registration_number, model_name, embedding)` table (or dual columns) so a new model can backfill offline before switching API reads.
- Retention and alerting: add a TTL/partitioning policy on `processed_messages` (e.g., 30 days) so it does not grow forever, and alert when `dead_letter_events` grows or RabbitMQ queue depth stays elevated.

## What is left

- Proper schema migrations (Alembic) instead of startup DDL in `app/db.py`.
- Optional query filters and reranking (for example, boosting companies in the same Malaysian state or same industry without hurting cross-state recall).
- Structured JSON logs, Prometheus metrics (consumer lag, embed latency, DLQ rate, API p95 latency), and OpenTelemetry tracing.
- Micro-batching in `app/consumer.py` (currently processes one message at a time; fast enough here because of the LRU cache and `embedded_text_hash` skip).
- Dedicated RabbitMQ end-to-end test in `tests/test_integration.py` (the integration suite currently exercises `process_message` directly against Postgres plus live FastAPI calls; RabbitMQ publish/consume is verified manually via `producer.publish` and `app.consumer`).

## AI tools used

I used an AI coding assistant (Antigravity / Gemini) during this assignment to inspect `data/feed.jsonl` for anomalies, compare candidate multilingual CPU embedding models, draft the Python modules and test suite, and review `DESIGN.md` and `README.md` for clarity. I reviewed, ran, and verified all code, evaluation numbers, and tests locally.
