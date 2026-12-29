import asyncpg
from pgvector.asyncpg import register_vector

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS companies (
    registration_number TEXT PRIMARY KEY,
    company_name TEXT,
    nature_of_business TEXT,
    state TEXT,
    industry TEXT,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'struck_off')),
    updated_at TIMESTAMPTZ NOT NULL,
    embedding vector(384),
    embedded_text_hash TEXT,
    embedding_source TEXT CHECK (embedding_source IN ('nature_of_business', 'fallback')),
    embedding_model TEXT,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_companies_embedding_hnsw
    ON companies USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE status = 'active' AND embedding IS NOT NULL;

CREATE TABLE IF NOT EXISTS processed_messages (
    message_id TEXT PRIMARY KEY,
    registration_number TEXT,
    outcome TEXT NOT NULL CHECK (
        outcome IN ('upserted', 'struck_off', 'stale_ignored', 'dead_lettered')
    ),
    processed_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS dead_letter_events (
    id BIGSERIAL PRIMARY KEY,
    message_id TEXT UNIQUE,
    raw_payload TEXT NOT NULL,
    error_reason TEXT NOT NULL,
    received_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


async def create_pool(dsn: str, init_schema: bool = True) -> asyncpg.Pool:
    if init_schema:
        # Extension must exist before register_vector queries pg_type on pooled connections.
        conn = await asyncpg.connect(dsn)
        try:
            await conn.execute(SCHEMA_SQL)
        finally:
            await conn.close()
    return await asyncpg.create_pool(dsn, min_size=2, max_size=10, init=register_vector)
