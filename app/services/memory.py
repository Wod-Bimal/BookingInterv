"""Chat history stored in Redis."""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, Protocol, cast

from redis import Redis
from redis.exceptions import RedisError

from app.core.config import get_settings

logger = logging.getLogger(__name__)

Role = Literal["user", "assistant"]


@dataclass(frozen=True)
class ChatMessage:
    """One message in a conversation."""

    role: Role
    content: str


class MemoryStoreError(Exception):
    """Chat memory (Redis) could not be read or written."""


class ChatMemory(Protocol):
    """Interface used by the rest of the app."""

    def get_history(self, session_id: str) -> list[ChatMessage]:
        """Return the stored messages of a session, oldest first."""
        ...

    def append(self, session_id: str, *messages: ChatMessage) -> None:
        """Add messages to the end of a session's history."""
        ...

    def clear(self, session_id: str) -> None:
        """Forget a session completely."""
        ...


@contextmanager
def _translate_errors() -> Iterator[None]:
    """Turn Redis exceptions into our own MemoryStoreError."""
    try:
        yield
    except RedisError as exc:
        raise MemoryStoreError(f"Redis request failed: {exc}") from exc


def _key(session_id: str) -> str:
    return f"chat:{session_id}"


class RedisChatMemory:
    """Stores each session as a Redis list of JSON messages, with a TTL."""

    def __init__(self, client: Redis, ttl_seconds: int, max_messages: int) -> None:
        self._redis = client
        self._ttl = ttl_seconds
        self._max_messages = max_messages

    def get_history(self, session_id: str) -> list[ChatMessage]:
        with _translate_errors():
            raw_items = cast(list[str], self._redis.lrange(_key(session_id), 0, -1))

        messages: list[ChatMessage] = []
        for raw in raw_items:
            try:
                data = json.loads(raw)
                role, content = data["role"], data["content"]
            except (json.JSONDecodeError, KeyError, TypeError):
                logger.warning("Skipping corrupt message in session %s", session_id)
                continue
            if role in ("user", "assistant") and isinstance(content, str):
                messages.append(ChatMessage(role=role, content=content))
        return messages

    def append(self, session_id: str, *messages: ChatMessage) -> None:
        if not messages:
            return
        payloads = [json.dumps({"role": m.role, "content": m.content}) for m in messages]
        key = _key(session_id)
        with _translate_errors():
            pipe = self._redis.pipeline()  # runs all 3 commands atomically
            pipe.rpush(key, *payloads)
            pipe.ltrim(key, -self._max_messages, -1)  # keep only the newest N
            pipe.expire(key, self._ttl)  # refresh the expiry
            pipe.execute()

    def clear(self, session_id: str) -> None:
        with _translate_errors():
            self._redis.delete(_key(session_id))


@lru_cache
def get_redis() -> Redis:
    """One shared Redis client for the whole app."""
    return Redis.from_url(
        get_settings().redis_url,
        decode_responses=True,
        socket_connect_timeout=3,
        socket_timeout=3,
    )


@lru_cache
def get_memory() -> ChatMemory:
    """Build the Redis-backed memory once (also a FastAPI dependency)."""
    settings = get_settings()
    return RedisChatMemory(
        get_redis(),
        ttl_seconds=settings.chat_ttl_seconds,
        max_messages=settings.chat_max_messages,
    )