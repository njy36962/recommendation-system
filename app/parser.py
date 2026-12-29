import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from typing import Literal

MYT = timezone(timedelta(hours=8))
_REPEATED_PHRASE_RE = re.compile(r"(.{3,200}?)(?:\s+\1){2,}")
_MAX_TEXT_LEN = 1000


class ParseError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class UpsertEvent:
    registration_number: str
    updated_at: datetime
    company_name: str
    nature_of_business: str | None
    state: str | None
    industry: str | None


@dataclass(frozen=True, slots=True)
class StruckOffEvent:
    registration_number: str
    updated_at: datetime


ParsedEvent = UpsertEvent | StruckOffEvent


def normalize_registration_number(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ParseError("registrationNumber must be a non-empty string")
    return value.strip().upper()


def parse_updated_at(value: object) -> datetime:
    if value is None or isinstance(value, bool):
        raise ParseError("updatedAt is missing or invalid")
    if isinstance(value, (int, float)):
        ts = value / 1000.0 if value > 1e12 else float(value)
        try:
            return datetime.fromtimestamp(ts, tz=UTC)
        except (OverflowError, OSError, ValueError) as exc:
            raise ParseError(f"Invalid numeric updatedAt: {value}") from exc
    if isinstance(value, str) and value.strip():
        try:
            dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError as exc:
            raise ParseError(f"Invalid ISO updatedAt: {value}") from exc
        if dt.tzinfo is None:
            # Naive upstream timestamps represent Malaysia time (UTC+8), not UTC.
            dt = dt.replace(tzinfo=MYT)
        return dt.astimezone(UTC)
    raise ParseError(f"Unsupported updatedAt type: {type(value).__name__}")


def normalize_state(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ParseError("state must be a string or null")
    cleaned = " ".join(value.split())
    return cleaned.title() if cleaned else None


def normalize_optional_text(value: object, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ParseError(f"{field} must be a string or null")
    cleaned = " ".join(value.split())
    return cleaned or None


def clean_business_text(value: object) -> str | None:
    cleaned = normalize_optional_text(value, "natureOfBusiness")
    if cleaned is None:
        return None
    match = _REPEATED_PHRASE_RE.fullmatch(cleaned)
    if match:
        cleaned = match.group(1)
    return cleaned[:_MAX_TEXT_LEN]


def parse_event(raw_bytes: bytes) -> ParsedEvent:
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ParseError(f"Malformed JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise ParseError("Event payload must be a JSON object")

    event_type = payload.get("type")
    if event_type not in ("company-upserted", "company-struck-off"):
        raise ParseError(f"Unsupported event type: {event_type!r}")

    reg_num = normalize_registration_number(payload.get("registrationNumber"))
    updated_at = parse_updated_at(payload.get("updatedAt"))

    if event_type == "company-struck-off":
        return StruckOffEvent(registration_number=reg_num, updated_at=updated_at)

    data = payload.get("data")
    if not isinstance(data, dict):
        raise ParseError("company-upserted requires a JSON object in data")

    company_name = normalize_optional_text(data.get("companyName"), "companyName")
    if not company_name:
        raise ParseError("companyName must be a non-empty string")

    return UpsertEvent(
        registration_number=reg_num,
        updated_at=updated_at,
        company_name=company_name,
        nature_of_business=clean_business_text(data.get("natureOfBusiness")),
        state=normalize_state(data.get("state")),
        industry=normalize_optional_text(data.get("industry"), "industry"),
    )


def build_embedding_input(
    event: UpsertEvent,
) -> tuple[str, Literal["nature_of_business", "fallback"], str]:
    if event.nature_of_business:
        text = event.nature_of_business
        source: Literal["nature_of_business", "fallback"] = "nature_of_business"
    else:
        text = f"{event.industry}: {event.company_name}" if event.industry else event.company_name
        source = "fallback"
    text_hash = hashlib.sha256(f"{source}:{text}".encode()).hexdigest()
    return text, source, text_hash
