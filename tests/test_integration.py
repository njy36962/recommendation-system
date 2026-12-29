import hashlib
from collections import Counter
from pathlib import Path

import httpx
import pytest

from app.api import STRUCK_OFF_NOTICE, create_app
from app.config import Settings
from app.consumer import process_message
from app.db import create_pool
from app.embeddings import Embedder

FEED_PATH = Path("data/feed.jsonl")
STRUCK_OFF_REGS = {
    "SYN-001748",
    "SYN-000576",
    "SYN-000561",
    "SYN-001822",
    "SYN-000188",
    "SYN-000403",
    "SYN-000186",
    "SYN-001722",
}


@pytest.mark.asyncio
async def test_full_feed_ingestion_idempotency_and_api() -> None:
    settings = Settings()
    pool = await create_pool(settings.dsn, init_schema=True)
    embedder = Embedder(settings.embedding_model)

    try:
        await pool.execute(
            "TRUNCATE companies, processed_messages, dead_letter_events RESTART IDENTITY"
        )

        lines = FEED_PATH.read_bytes().splitlines()
        outcomes: Counter[str] = Counter()
        for raw in lines:
            msg_id = hashlib.sha256(raw).hexdigest()
            outcome = await process_message(pool, embedder, msg_id, raw, settings.embedding_model)
            outcomes[outcome] += 1

        total_companies = await pool.fetchval("SELECT COUNT(*) FROM companies")
        active_companies = await pool.fetchval(
            "SELECT COUNT(*) FROM companies WHERE status = 'active'"
        )
        struck_off_companies = await pool.fetchval(
            "SELECT COUNT(*) FROM companies WHERE status = 'struck_off'"
        )
        dead_letters = await pool.fetchval("SELECT COUNT(*) FROM dead_letter_events")
        bad_regs = await pool.fetchval(
            "SELECT COUNT(*) FROM companies WHERE registration_number !~ '^SYN-[0-9]{6}$'"
        )

        assert total_companies == 2000
        assert active_companies == 1992
        assert struck_off_companies == 8
        assert dead_letters == 32
        assert bad_regs == 0
        assert outcomes["stale_ignored"] > 0
        assert outcomes["duplicate"] > 0

        # Out-of-order check: SYN-000675 must keep its 20:38 description, not the late 14:49 one.
        ooo_row = await pool.fetchrow(
            "SELECT nature_of_business FROM companies WHERE registration_number = 'SYN-000675'"
        )
        assert ooo_row["nature_of_business"] == "Cold chain transport and storage of frozen goods"

        # Repeated-phrase spam check.
        spam_row = await pool.fetchrow(
            "SELECT nature_of_business FROM companies WHERE registration_number = 'SYN-001016'"
        )
        assert spam_row["nature_of_business"] == "Perunding pengurusan untuk PKS"

        # Fallback embedding check for blank/null natureOfBusiness.
        fb_row = await pool.fetchrow(
            """
            SELECT embedding_source, (embedding IS NOT NULL) AS has_vec
            FROM companies
            WHERE registration_number = 'SYN-001869'
            """
        )
        assert fb_row["embedding_source"] == "fallback"
        assert fb_row["has_vec"] is True

        # Replay idempotency check.
        for raw in lines[:50]:
            msg_id = hashlib.sha256(raw).hexdigest()
            assert (
                await process_message(pool, embedder, msg_id, raw, settings.embedding_model)
                == "duplicate"
            )
        assert await pool.fetchval("SELECT COUNT(*) FROM companies") == 2000
        assert await pool.fetchval("SELECT COUNT(*) FROM dead_letter_events") == 32

        # Live FastAPI checks against the ingested Postgres + pgvector data.
        app = create_app(settings)
        app.state.pool = pool
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json() == {
                "status": "ok",
                "companiesCount": 2000,
                "activeCount": 1992,
                "deadLetterCount": 32,
            }

            sim_resp = await client.get("/companies/syn-001550/similar?limit=4")
            assert sim_resp.status_code == 200
            sim_data = sim_resp.json()
            assert sim_data["company"]["registrationNumber"] == "SYN-001550"
            assert sim_data["notice"] is None
            cards = sim_data["similar"]
            assert len(cards) == 4
            assert all(c["registrationNumber"] != "SYN-001550" for c in cards)
            assert all(c["registrationNumber"] not in STRUCK_OFF_REGS for c in cards)
            scores = [c["similarityScore"] for c in cards]
            assert scores == sorted(scores, reverse=True)
            assert all(c["industry"] == "Food & Beverage" for c in cards)

            struck_resp = await client.get("/companies/SYN-000186/similar?limit=4")
            assert struck_resp.status_code == 200
            struck_data = struck_resp.json()
            assert struck_data["company"]["status"] == "struck_off"
            assert struck_data["notice"] == STRUCK_OFF_NOTICE
            assert len(struck_data["similar"]) == 4
            assert all(
                c["registrationNumber"] not in STRUCK_OFF_REGS for c in struck_data["similar"]
            )

            assert (await client.get("/companies/SYN-999999/similar")).status_code == 404
            assert (await client.get("/companies/SYN-001550/similar?limit=0")).status_code == 422
    finally:
        await pool.close()
