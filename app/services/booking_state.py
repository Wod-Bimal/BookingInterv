"""The booking being collected for a session, stored in Redis."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, time
from functools import lru_cache
from typing import Protocol, cast

from pydantic import BaseModel, ValidationError
from redis import Redis
from redis.exceptions import RedisError

from app.core.config import get_settings
from app.services.memory import MemoryStoreError, get_redis


class BookingDraft(BaseModel):
    """Booking details collected so far. Only validated values are stored."""

    name: str | None = None
    email: str | None = None
    interview_date: date | None = None
    interview_time: time | None = None

    def missing_fields(self) -> list[str]:
        return [f for f in type(self).model_fields if getattr(self, f) is None]


class BookingStateStore(Protocol):
    """Interface used by the rest of the app."""

    def get(self, session_id: str) -> BookingDraft | None:
        """Return the draft in progress, or None."""
        ...

    def save(self, session_id: str, draft: BookingDraft) -> None:
        """Store the draft (refreshes its expiry)."""
        ...

    def clear(self, session_id: str) -> None:
        """Delete the draft."""
        ...


@contextmanager
def _translate_errors() -> Iterator[None]:
    try:
        yield
    except RedisError as exc:
        raise MemoryStoreError(f"Redis request failed: {exc}") from exc


def _key(session_id: str) -> str:
    return f"booking:{session_id}"


class RedisBookingState:
    """Keeps the draft as one JSON string with a TTL."""

    def __init__(self, client: Redis, ttl_seconds: int) -> None:
        self._redis = client
        self._ttl = ttl_seconds

    def get(self, session_id: str) -> BookingDraft | None:
        with _translate_errors():
            raw = cast(str | None, self._redis.get(_key(session_id)))
        if raw is None:
            return None
        try:
            return BookingDraft.model_validate_json(raw)
        except ValidationError:
            return None

    def save(self, session_id: str, draft: BookingDraft) -> None:
        with _translate_errors():
            self._redis.set(_key(session_id), draft.model_dump_json(), ex=self._ttl)

    def clear(self, session_id: str) -> None:
        with _translate_errors():
            self._redis.delete(_key(session_id))


@lru_cache
def get_booking_state() -> BookingStateStore:
    """Build the store once (also a FastAPI dependency)."""
    return RedisBookingState(get_redis(), ttl_seconds=get_settings().chat_ttl_seconds)