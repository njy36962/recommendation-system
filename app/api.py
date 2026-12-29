from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

import asyncpg
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

from app.config import Settings
from app.db import create_pool

STRUCK_OFF_NOTICE = (
    "This company has been struck off and removed from recommendations. "
    "Showing active similar companies instead."
)
STRUCK_OFF_NO_PROFILE_NOTICE = (
    "This company has been struck off and removed from recommendations. "
    "No business profile is available to compute similar companies."
)


class ApiModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class CompanyProfile(ApiModel):
    registration_number: str
    company_name: str | None
    nature_of_business: str | None
    state: str | None
    industry: str | None
    status: Literal["active", "struck_off"]
    updated_at: datetime


class SimilarCompanyCard(ApiModel):
    registration_number: str
    company_name: str
    industry: str | None
    state: str | None
    similarity_score: float


class SimilarCompaniesResponse(ApiModel):
    company: CompanyProfile
    notice: str | None = None
    similar: list[SimilarCompanyCard]


class HealthResponse(ApiModel):
    status: Literal["ok"]
    companies_count: int
    active_count: int
    dead_letter_count: int


def _normalize_path_reg(registration_number: str) -> str:
    return registration_number.strip().upper()


def _row_to_profile(row: asyncpg.Record) -> CompanyProfile:
    return CompanyProfile(
        registration_number=row["registration_number"],
        company_name=row["company_name"],
        nature_of_business=row["nature_of_business"],
        state=row["state"],
        industry=row["industry"],
        status=row["status"],
        updated_at=row["updated_at"],
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pool = await create_pool(cfg.dsn, init_schema=True)
        try:
            yield
        finally:
            await app.state.pool.close()

    app = FastAPI(
        title="OneCredit Similar Companies API",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        pool: asyncpg.Pool = request.app.state.pool
        try:
            row = await pool.fetchrow(
                """
                SELECT
                    (SELECT COUNT(*) FROM companies) AS companies_count,
                    (SELECT COUNT(*) FROM companies WHERE status = 'active') AS active_count,
                    (SELECT COUNT(*) FROM dead_letter_events) AS dead_letter_count
                """
            )
        except (asyncpg.PostgresError, OSError, TimeoutError) as exc:
            raise HTTPException(status_code=503, detail="Database unavailable") from exc
        return HealthResponse(
            status="ok",
            companies_count=row["companies_count"],
            active_count=row["active_count"],
            dead_letter_count=row["dead_letter_count"],
        )

    @app.get("/companies/{registration_number}", response_model=CompanyProfile)
    async def get_company(registration_number: str, request: Request) -> CompanyProfile:
        reg = _normalize_path_reg(registration_number)
        pool: asyncpg.Pool = request.app.state.pool
        try:
            row = await pool.fetchrow(
                """
                SELECT registration_number, company_name, nature_of_business,
                       state, industry, status, updated_at
                FROM companies
                WHERE registration_number = $1
                """,
                reg,
            )
        except (asyncpg.PostgresError, OSError, TimeoutError) as exc:
            raise HTTPException(status_code=503, detail="Database unavailable") from exc
        if row is None:
            raise HTTPException(status_code=404, detail=f"Company {reg} not found")
        return _row_to_profile(row)

    @app.get("/companies/{registration_number}/similar", response_model=SimilarCompaniesResponse)
    async def get_similar_companies(
        registration_number: str,
        request: Request,
        limit: int = Query(default=4, ge=1, le=50),
    ) -> SimilarCompaniesResponse:
        reg = _normalize_path_reg(registration_number)
        pool: asyncpg.Pool = request.app.state.pool
        try:
            target = await pool.fetchrow(
                """
                SELECT registration_number, company_name, nature_of_business,
                       state, industry, status, updated_at, embedding
                FROM companies
                WHERE registration_number = $1
                """,
                reg,
            )
            if target is None:
                raise HTTPException(status_code=404, detail=f"Company {reg} not found")

            profile = _row_to_profile(target)
            if target["embedding"] is None:
                notice = (
                    STRUCK_OFF_NO_PROFILE_NOTICE
                    if profile.status == "struck_off"
                    else "No embedding is available for this company."
                )
                return SimilarCompaniesResponse(company=profile, notice=notice, similar=[])

            notice = STRUCK_OFF_NOTICE if profile.status == "struck_off" else None
            rows = await pool.fetch(
                """
                SELECT registration_number, company_name, industry, state,
                       1 - (embedding <=> $1) AS similarity_score
                FROM companies
                WHERE status = 'active'
                  AND embedding IS NOT NULL
                  AND registration_number <> $2
                ORDER BY embedding <=> $1
                LIMIT $3
                """,
                target["embedding"],
                reg,
                limit,
            )
        except HTTPException:
            raise
        except (asyncpg.PostgresError, OSError, TimeoutError) as exc:
            raise HTTPException(status_code=503, detail="Database unavailable") from exc

        cards = [
            SimilarCompanyCard(
                registration_number=r["registration_number"],
                company_name=r["company_name"],
                industry=r["industry"],
                state=r["state"],
                similarity_score=round(float(r["similarity_score"]), 4),
            )
            for r in rows
        ]
        return SimilarCompaniesResponse(company=profile, notice=notice, similar=cards)

    return app


app = create_app()
