import asyncio
import contextlib
import hashlib
import logging
from collections import Counter

import aio_pika
import asyncpg

from app.config import Settings
from app.db import create_pool
from app.embeddings import Embedder
from app.parser import ParseError, StruckOffEvent, UpsertEvent, build_embedding_input, parse_event

logger = logging.getLogger(__name__)

_UPSERT_COMPANY_SQL = """
INSERT INTO companies (
    registration_number,
    company_name,
    nature_of_business,
    state,
    industry,
    status,
    updated_at,
    embedding,
    embedded_text_hash,
    embedding_source,
    embedding_model,
    ingested_at
)
VALUES ($1, $2, $3, $4, $5, 'active', $6, $7, $8, $9, $10, now())
ON CONFLICT (registration_number) DO UPDATE
SET company_name = EXCLUDED.company_name,
    nature_of_business = EXCLUDED.nature_of_business,
    state = EXCLUDED.state,
    industry = EXCLUDED.industry,
    status = 'active',
    updated_at = EXCLUDED.updated_at,
    embedding = COALESCE(EXCLUDED.embedding, companies.embedding),
    embedded_text_hash = CASE
        WHEN EXCLUDED.embedding IS NOT NULL THEN EXCLUDED.embedded_text_hash
        ELSE companies.embedded_text_hash
    END,
    embedding_source = CASE
        WHEN EXCLUDED.embedding IS NOT NULL THEN EXCLUDED.embedding_source
        ELSE companies.embedding_source
    END,
    embedding_model = CASE
        WHEN EXCLUDED.embedding IS NOT NULL THEN EXCLUDED.embedding_model
        ELSE companies.embedding_model
    END,
    ingested_at = now()
WHERE companies.updated_at <= EXCLUDED.updated_at
RETURNING registration_number
"""

_STRUCK_OFF_SQL = """
INSERT INTO companies (registration_number, status, updated_at, ingested_at)
VALUES ($1, 'struck_off', $2, now())
ON CONFLICT (registration_number) DO UPDATE
SET status = 'struck_off',
    updated_at = EXCLUDED.updated_at,
    ingested_at = now()
WHERE companies.updated_at <= EXCLUDED.updated_at
RETURNING registration_number
"""


async def process_message(
    pool: asyncpg.Pool,
    embedder: Embedder,
    message_id: str,
    body: bytes,
    model_name: str,
) -> str:
    if await pool.fetchval("SELECT 1 FROM processed_messages WHERE message_id = $1", message_id):
        return "duplicate"

    try:
        event = parse_event(body)
    except ParseError as exc:
        raw_text = body.decode("utf-8", errors="replace")
        async with pool.acquire() as conn, conn.transaction():
            await conn.execute(
                """
                INSERT INTO dead_letter_events (message_id, raw_payload, error_reason)
                VALUES ($1, $2, $3)
                ON CONFLICT (message_id) DO NOTHING
                """,
                message_id,
                raw_text,
                str(exc),
            )
            await conn.execute(
                """
                INSERT INTO processed_messages (message_id, registration_number, outcome)
                VALUES ($1, NULL, 'dead_lettered')
                ON CONFLICT (message_id) DO NOTHING
                """,
                message_id,
            )
        return "dead_lettered"

    if isinstance(event, StruckOffEvent):
        async with pool.acquire() as conn, conn.transaction():
            if await conn.fetchval(
                "SELECT 1 FROM processed_messages WHERE message_id = $1", message_id
            ):
                return "duplicate"
            applied = await conn.fetchval(
                _STRUCK_OFF_SQL, event.registration_number, event.updated_at
            )
            outcome = "struck_off" if applied else "stale_ignored"
            await conn.execute(
                """
                INSERT INTO processed_messages (message_id, registration_number, outcome)
                VALUES ($1, $2, $3)
                ON CONFLICT (message_id) DO NOTHING
                """,
                message_id,
                event.registration_number,
                outcome,
            )
        return outcome

    assert isinstance(event, UpsertEvent)
    existing = await pool.fetchrow(
        """
        SELECT updated_at, embedded_text_hash, embedding_model,
               (embedding IS NOT NULL) AS has_embedding
        FROM companies
        WHERE registration_number = $1
        """,
        event.registration_number,
    )
    if existing and existing["updated_at"] > event.updated_at:
        await pool.execute(
            """
            INSERT INTO processed_messages (message_id, registration_number, outcome)
            VALUES ($1, $2, 'stale_ignored')
            ON CONFLICT (message_id) DO NOTHING
            """,
            message_id,
            event.registration_number,
        )
        return "stale_ignored"

    embed_text, embed_source, text_hash = build_embedding_input(event)
    needs_embedding = (
        existing is None
        or not existing["has_embedding"]
        or existing["embedded_text_hash"] != text_hash
        or existing["embedding_model"] != model_name
    )
    vector = await embedder.embed(embed_text) if needs_embedding else None

    async with pool.acquire() as conn, conn.transaction():
        if await conn.fetchval(
            "SELECT 1 FROM processed_messages WHERE message_id = $1", message_id
        ):
            return "duplicate"
        applied = await conn.fetchval(
            _UPSERT_COMPANY_SQL,
            event.registration_number,
            event.company_name,
            event.nature_of_business,
            event.state,
            event.industry,
            event.updated_at,
            vector,
            text_hash,
            embed_source,
            model_name,
        )
        outcome = "upserted" if applied else "stale_ignored"
        await conn.execute(
            """
            INSERT INTO processed_messages (message_id, registration_number, outcome)
            VALUES ($1, $2, $3)
            ON CONFLICT (message_id) DO NOTHING
            """,
            message_id,
            event.registration_number,
            outcome,
        )
    return outcome


async def run_consumer(settings: Settings | None = None) -> None:
    cfg = settings or Settings()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    logger.info("Initializing database pool and loading embedding model %s", cfg.embedding_model)
    pool = await create_pool(cfg.dsn, init_schema=True)
    embedder = Embedder(cfg.embedding_model)
    connection = await aio_pika.connect_robust(cfg.amqp_url)
    counts: Counter[str] = Counter()

    try:
        async with connection:
            channel = await connection.channel()
            await channel.set_qos(prefetch_count=cfg.prefetch_count)
            # Registry owns this queue with no extra args (DLX args fail with PRECONDITION_FAILED).
            queue = await channel.declare_queue(cfg.queue_name, durable=True)
            logger.info("Consuming from queue %s", cfg.queue_name)

            async with queue.iterator() as queue_iter:
                async for message in queue_iter:
                    msg_id = message.message_id or hashlib.sha256(message.body).hexdigest()
                    try:
                        outcome = await process_message(
                            pool, embedder, msg_id, message.body, cfg.embedding_model
                        )
                        await message.ack()
                        counts[outcome] += 1
                        total = sum(counts.values())
                        if total % 500 == 0:
                            logger.info("Processed %d messages: %s", total, dict(counts))
                    except asyncpg.PostgresError, OSError, TimeoutError:
                        logger.exception("Transient error processing %s; requeueing", msg_id)
                        await asyncio.sleep(0.5)
                        await message.nack(requeue=True)
    finally:
        logger.info("Consumer stopping. Totals: %s", dict(counts))
        await pool.close()


def main() -> None:
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run_consumer())


if __name__ == "__main__":
    main()
