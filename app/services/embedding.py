"""Turn text into embedding vectors using Gemini."""

import logging
import math
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from functools import lru_cache
from typing import Protocol

from google import genai
from google.genai import errors, types

from app.core.config import get_settings

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 50
MAX_ATTEMPTS = 4
MAX_RETRY_DELAY = 90.0
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 503})


class EmbeddingError(Exception):
    """Embedding generation failed."""


class EmbeddingRateLimitError(EmbeddingError):
    """The embedding provider's rate limit was hit and retries did not help."""


class Embedder(Protocol):
    """Interface used by the rest of the app (easy to fake in tests)."""

    @property
    def dimensions(self) -> int:
        """Length of every vector this embedder returns."""
        ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed chunks that will be stored in the vector DB."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a user's question for searching."""
        ...


class SlidingWindowLimiter:
    """Blocks callers so no more than `limit` items are used per `window` seconds."""

    def __init__(
        self,
        limit: int,
        window: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if limit <= 0:
            raise ValueError("limit must be positive.")
        self._limit = limit
        self._window = window
        self._clock = clock
        self._sleep = sleep
        self._events: deque[tuple[float, int]] = deque()  # (timestamp, amount)
        self._lock = threading.Lock()  # one limiter is shared by all requests

    def acquire(self, amount: int) -> None:
        """Wait until `amount` more items fit in the current window, then claim them."""
        amount = min(amount, self._limit)
        with self._lock:
            while True:
                now = self._clock()
                while self._events and now - self._events[0][0] >= self._window:
                    self._events.popleft()
                used = sum(n for _, n in self._events)
                if used + amount <= self._limit:
                    self._events.append((now, amount))
                    return
                wait = self._window - (now - self._events[0][0])
                logger.info("Rate limiter: waiting %.0fs before the next batch", wait)
                self._sleep(max(wait, 0.1))


def _server_retry_delay(exc: errors.APIError) -> float | None:
    """Read the 'retryDelay' (for example '51s') that Gemini puts in a 429 error."""
    body = exc.details
    if not isinstance(body, dict):
        return None
    error = body.get("error")
    if not isinstance(error, dict):
        return None
    for item in error.get("details", []):
        if isinstance(item, dict) and "retryDelay" in item:
            match = re.fullmatch(r"(\d+(?:\.\d+)?)s", str(item["retryDelay"]))
            if match:
                return float(match.group(1))
    return None


class GeminiEmbedder:
    """Embedder backed by the Gemini API."""

    def __init__(
        self,
        api_key: str,
        model: str,
        dimensions: int,
        max_per_minute: int,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._dimensions = dimensions
        self._batch_size = min(batch_size, max_per_minute)
        self._limiter = SlidingWindowLimiter(limit=max_per_minute)

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], task_type="RETRIEVAL_QUERY")[0]

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        """Embed texts in batches, keeping the original order."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vectors.extend(self._embed_batch(batch, task_type))
        return vectors

    def _embed_batch(self, batch: list[str], task_type: str) -> list[list[float]]:
        """One API call, throttled, and retried when Gemini says to slow down."""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self._limiter.acquire(len(batch))
            try:
                response = self._client.models.embed_content(
                    model=self._model,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self._dimensions,
                    ),
                )
            except errors.APIError as exc:
                if exc.code in RETRYABLE_STATUS_CODES and attempt < MAX_ATTEMPTS:
                    server_delay = _server_retry_delay(exc)
                    base = server_delay if server_delay is not None else 2**attempt
                    delay = min(base + 1, MAX_RETRY_DELAY)
                    logger.warning("Gemini error %s, retrying in %.0fs", exc.code, delay)
                    time.sleep(delay)
                    continue
                if exc.code == 429:
                    raise EmbeddingRateLimitError("Gemini rate limit exceeded.") from exc
                raise EmbeddingError(f"Gemini embedding failed: {exc}") from exc
            return self._to_vectors(response, expected=len(batch))
        raise EmbeddingError("Gemini embedding failed after retries.")  # unreachable

    def _to_vectors(
        self, response: types.EmbedContentResponse, expected: int
    ) -> list[list[float]]:
        embeddings = response.embeddings or []
        if len(embeddings) != expected:
            raise EmbeddingError(
                f"Expected {expected} embeddings, received {len(embeddings)}."
            )
        vectors: list[list[float]] = []
        for item in embeddings:
            if not item.values:
                raise EmbeddingError("Gemini returned an empty embedding.")
            vectors.append(normalize(item.values))
        return vectors


def normalize(vector: list[float]) -> list[float]:
    """Scale a vector to length 1 so cosine similarity behaves consistently."""
    length = math.sqrt(sum(x * x for x in vector))
    if length == 0:
        return vector
    return [x / length for x in vector]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Similarity between two vectors: 1 = same meaning, 0 = unrelated."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)


@lru_cache
def get_embedder() -> Embedder:
    """Build the embedder once (also used later as a FastAPI dependency)."""
    settings = get_settings()
    return GeminiEmbedder(
        api_key=settings.gemini_api_key,
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        max_per_minute=settings.embedding_max_per_minute,
    )