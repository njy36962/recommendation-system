from datetime import UTC, datetime
from typing import Any

import asyncpg
import httpx

from app.api import STRUCK_OFF_NO_PROFILE_NOTICE, STRUCK_OFF_NOTICE, create_app


class _FakePool:
    def __init__(
        self,
        *,
        row: dict[str, Any] | None = None,
        rows: list[dict[str, Any]] | None = None,
        fail: Exception | None = None,
    ) -> None:
        self._row = row
        self._rows = rows or []
        self._fail = fail

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        if self._fail:
            raise self._fail
        return self._row

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        if self._fail:
            raise self._fail
        return self._rows


def _client_with_pool(pool: _FakePool) -> httpx.AsyncClient:
    app = create_app()
    app.state.pool = pool
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def test_similar_not_found_returns_404() -> None:
    async with _client_with_pool(_FakePool(row=None)) as client:
        resp = await client.get("/companies/SYN-999999/similar")
    assert resp.status_code == 404
    assert "SYN-999999" in resp.json()["detail"]


async def test_similar_invalid_limit_returns_422() -> None:
    async with _client_with_pool(_FakePool()) as client:
        r0 = await client.get("/companies/SYN-001550/similar?limit=0")
        r99 = await client.get("/companies/SYN-001550/similar?limit=99")
    assert r0.status_code == 422
    assert r99.status_code == 422


async def test_similar_struck_off_returns_notice_and_active_cards() -> None:
    target = {
        "registration_number": "SYN-000186",
        "company_name": "Indah Prima Tani Enterprise",
        "nature_of_business": "Poultry farming and egg production",
        "state": "Pahang",
        "industry": "Agriculture",
        "status": "struck_off",
        "updated_at": datetime(2026, 8, 14, 8, 54, 31, tzinfo=UTC),
        "embedding": [0.1] * 384,
    }
    neighbors = [
        {
            "registration_number": "SYN-001448",
            "company_name": "Unity Sinar Farm Sdn. Bhd.",
            "industry": "Agriculture",
            "state": "Sabah",
            "similarity_score": 0.99999,
        }
    ]
    async with _client_with_pool(_FakePool(row=target, rows=neighbors)) as client:
        resp = await client.get("/companies/syn-000186/similar?limit=1")
    assert resp.status_code == 200
    body = resp.json()
    assert body["company"]["registrationNumber"] == "SYN-000186"
    assert body["company"]["status"] == "struck_off"
    assert body["notice"] == STRUCK_OFF_NOTICE
    assert len(body["similar"]) == 1
    assert body["similar"][0]["similarityScore"] == 1.0


async def test_similar_struck_off_without_embedding_returns_empty_list() -> None:
    tombstone = {
        "registration_number": "SYN-000999",
        "company_name": None,
        "nature_of_business": None,
        "state": None,
        "industry": None,
        "status": "struck_off",
        "updated_at": datetime(2026, 8, 14, 8, 54, 31, tzinfo=UTC),
        "embedding": None,
    }
    async with _client_with_pool(_FakePool(row=tombstone)) as client:
        resp = await client.get("/companies/SYN-000999/similar")
    assert resp.status_code == 200
    body = resp.json()
    assert body["notice"] == STRUCK_OFF_NO_PROFILE_NOTICE
    assert body["similar"] == []


async def test_health_returns_503_when_db_down() -> None:
    pool = _FakePool(fail=asyncpg.PostgresConnectionError("down"))
    async with _client_with_pool(pool) as client:
        resp = await client.get("/health")
    assert resp.status_code == 503
