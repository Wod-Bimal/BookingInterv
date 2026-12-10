"""Turn text into embedding vectors using Gemini."""

import logging
import math
import time
from functools import lru_cache
from typing import Protocol

from google import genai
from google.genai import errors, types

from app.core.config import get_settings

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 50
MAX_ATTEMPTS = 4
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 503})


class EmbeddingError(Exception):
    """Embedding generation failed."""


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


class GeminiEmbedder:
    """Embedder backed by the Gemini API."""

    def __init__(
        self,
        api_key: str,
        model: str,
        dimensions: int,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._dimensions = dimensions
        self._batch_size = batch_size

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
        """One API call, retried with backoff on rate limits / temporary errors."""
        for attempt in range(1, MAX_ATTEMPTS + 1):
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
                retryable = exc.code in RETRYABLE_STATUS_CODES
                if retryable and attempt < MAX_ATTEMPTS:
                    delay = 2**attempt
                    logger.warning("Gemini error %s, retrying in %ss", exc.code, delay)
                    time.sleep(delay)
                    continue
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
    )