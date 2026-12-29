import json
from datetime import UTC, datetime

import pytest

from app.parser import (
    ParseError,
    StruckOffEvent,
    UpsertEvent,
    build_embedding_input,
    clean_business_text,
    parse_event,
    parse_updated_at,
)


def _encode(payload: object) -> bytes:
    return json.dumps(payload).encode("utf-8")


def test_parse_valid_upsert_and_normalization() -> None:
    raw = _encode(
        {
            "type": "company-upserted",
            "registrationNumber": " syn-001497 ",
            "updatedAt": "2026-08-14T09:00:00+08:00",
            "source": "ssm-batch",
            "ingestedBy": "partner-api",
            "data": {
                "companyName": "  Global Maju Sdn. Bhd.  ",
                "natureOfBusiness": "Production of rubber gloves for export",
                "state": "KUALA LUMPUR",
                "industry": "Manufacturing",
            },
        }
    )
    ev = parse_event(raw)
    assert isinstance(ev, UpsertEvent)
    assert ev.registration_number == "SYN-001497"
    assert ev.company_name == "Global Maju Sdn. Bhd."
    assert ev.state == "Kuala Lumpur"
    assert ev.industry == "Manufacturing"
    assert ev.updated_at == datetime(2026, 8, 14, 1, 0, 0, tzinfo=UTC)


def test_parse_struck_off_event() -> None:
    raw = _encode(
        {
            "type": "company-struck-off",
            "registrationNumber": "SYN-000186",
            "updatedAt": "2026-08-14T16:54:31+08:00",
        }
    )
    ev = parse_event(raw)
    assert isinstance(ev, StruckOffEvent)
    assert ev.registration_number == "SYN-000186"
    assert ev.updated_at == datetime(2026, 8, 14, 8, 54, 31, tzinfo=UTC)


def test_parse_updated_at_all_four_formats() -> None:
    myt = parse_updated_at("2026-08-14T09:06:19+08:00")
    utc_z = parse_updated_at("2026-08-14T01:06:19Z")
    naive = parse_updated_at("2026-08-14T09:06:19")
    epoch_ms = parse_updated_at(1786669579000)

    assert myt == utc_z == naive == epoch_ms
    later_myt = parse_updated_at("2026-08-14T16:27:19+08:00")
    assert naive < later_myt


def test_clean_business_text_collapses_repeated_spam_and_caps_length() -> None:
    repeated = " ".join(["Perunding pengurusan untuk PKS"] * 60)
    assert clean_business_text(repeated) == "Perunding pengurusan untuk PKS"

    long_unique = "a" * 1500
    assert len(clean_business_text(long_unique) or "") == 1000
    assert clean_business_text("   ") is None
    assert clean_business_text(None) is None


def test_build_embedding_input_primary_and_fallback() -> None:
    primary = UpsertEvent(
        registration_number="SYN-000001",
        updated_at=datetime(2026, 8, 14, 1, 0, tzinfo=UTC),
        company_name="Test Sdn. Bhd.",
        nature_of_business="Operating cafes",
        state="Selangor",
        industry="Food & Beverage",
    )
    text, source, h1 = build_embedding_input(primary)
    assert text == "Operating cafes"
    assert source == "nature_of_business"
    assert len(h1) == 64

    fb_with_ind = UpsertEvent(
        registration_number="SYN-001869",
        updated_at=datetime(2026, 8, 14, 1, 0, tzinfo=UTC),
        company_name="Seri Golden Plastik PLT",
        nature_of_business=None,
        state="Perak",
        industry="Manufacturing",
    )
    text2, source2, _ = build_embedding_input(fb_with_ind)
    assert text2 == "Manufacturing: Seri Golden Plastik PLT"
    assert source2 == "fallback"

    fb_name_only = UpsertEvent(
        registration_number="SYN-000048",
        updated_at=datetime(2026, 8, 14, 1, 0, tzinfo=UTC),
        company_name="Harmoni Sinar Consulting Trading",
        nature_of_business=None,
        state="Terengganu",
        industry=None,
    )
    text3, source3, _ = build_embedding_input(fb_name_only)
    assert text3 == "Harmoni Sinar Consulting Trading"
    assert source3 == "fallback"


@pytest.mark.parametrize(
    "raw",
    [
        (
            b'{"type": "company-upserted", "registrationNumber": "SYN-000509", '
            b'"data": {"companyName": "Bes'
        ),
        b"null",
        b"[]",
        _encode(
            {
                "type": "company-upserted",
                "updatedAt": "2026-08-14T09:00:00+08:00",
                "data": {"companyName": "No Reg"},
            }
        ),
        _encode(
            {
                "type": "company-upserted",
                "registrationNumber": 119,
                "updatedAt": "2026-08-14T09:00:00+08:00",
                "data": {"companyName": "X"},
            }
        ),
        _encode(
            {
                "type": "company-upserted",
                "registrationNumber": "SYN-000829",
                "data": {"companyName": "Unknown"},
            }
        ),
        _encode(
            {
                "type": "company-upserted",
                "registrationNumber": "SYN-000175",
                "updatedAt": "2026-08-14T09:17:46+08:00",
            }
        ),
        _encode(
            {
                "type": "company-upserted",
                "registrationNumber": "SYN-000737",
                "updatedAt": "2026-08-14T11:05:08+08:00",
                "data": "companyName=Foo; state=Perak",
            }
        ),
        _encode(
            {
                "type": "company-upserted",
                "registrationNumber": "SYN-000001",
                "updatedAt": True,
                "data": {"companyName": "X"},
            }
        ),
        _encode(
            {
                "type": "unknown-event",
                "registrationNumber": "SYN-000001",
                "updatedAt": "2026-08-14T09:00:00+08:00",
            }
        ),
        _encode(
            {
                "type": "company-upserted",
                "registrationNumber": "SYN-000001",
                "updatedAt": "2026-08-14T09:00:00+08:00",
                "data": {"companyName": "  "},
            }
        ),
    ],
)
def test_parse_event_rejects_poison_payloads(raw: bytes) -> None:
    with pytest.raises(ParseError):
        parse_event(raw)
