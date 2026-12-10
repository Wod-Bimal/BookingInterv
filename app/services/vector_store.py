"""Store and search chunk vectors in Qdrant."""

import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.core.config import get_settings

logger = logging.getLogger(__name__)

UPSERT_BATCH_SIZE = 100


class VectorStoreError(Exception):
    """A vector database operation failed."""


@dataclass(frozen=True)
class StoredChunk:
    """A chunk of a document, as stored in the payload."""

    document_id: str
    filename: str
    chunk_index: int
    text: str


@dataclass(frozen=True)
class SearchHit:
    """One search result: a chunk plus how similar it is to the query."""

    score: float  # cosine similarity, higher = more similar
    chunk: StoredChunk


class VectorStore(Protocol):
    """Interface used by the rest of the app."""

    def ensure_collection(self) -> None:
        """Create the collection if it does not exist yet."""
        ...

    def add_chunks(
        self,
        document_id: str,
        filename: str,
        chunks: list[str],
        vectors: list[list[float]],
    ) -> None:
        """Store chunks with their vectors."""
        ...

    def search(
        self,
        vector: list[float],
        top_k: int = 5,
        document_id: str | None = None,
    ) -> list[SearchHit]:
        """Return the top_k most similar chunks, best first."""
        ...

    def delete_document(self, document_id: str) -> None:
        """Remove every chunk that belongs to one document."""
        ...
    def ping(self) -> None:
        """Raise VectorStoreError if the database cannot be reached."""
        ...


@contextmanager
def _translate_errors() -> Iterator[None]:
    """Turn Qdrant client exceptions into our own VectorStoreError."""
    try:
        yield
    except (UnexpectedResponse, ResponseHandlingException) as exc:
        raise VectorStoreError(f"Qdrant request failed: {exc}") from exc


def _point_id(document_id: str, chunk_index: int) -> str:
    """Same document + same chunk number always gives the same id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{chunk_index}"))


def _document_filter(document_id: str) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=document_id),
            )
        ]
    )


class QdrantVectorStore:
    """VectorStore implementation backed by Qdrant."""

    def __init__(self, client: QdrantClient, collection: str, dimensions: int) -> None:
        self._client = client
        self._collection = collection
        self._dimensions = dimensions

    def ensure_collection(self) -> None:
        with _translate_errors():
            if self._client.collection_exists(self._collection):
                return
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=models.VectorParams(
                    size=self._dimensions,
                    distance=models.Distance.COSINE,
                ),
            )
            # Index lets us filter / delete by document_id quickly.
            self._client.create_payload_index(
                collection_name=self._collection,
                field_name="document_id",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
            logger.info("Created Qdrant collection '%s'", self._collection)
    def ping(self) -> None:
        with _translate_errors():
            self._client.get_collections()

    def add_chunks(
        self,
        document_id: str,
        filename: str,
        chunks: list[str],
        vectors: list[list[float]],
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length.")

        points = [
            models.PointStruct(
                id=_point_id(document_id, index),
                vector=vector,
                payload={
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_index": index,
                    "text": text,
                },
            )
            for index, (text, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]

        with _translate_errors():
            for start in range(0, len(points), UPSERT_BATCH_SIZE):
                self._client.upsert(
                    collection_name=self._collection,
                    points=points[start : start + UPSERT_BATCH_SIZE],
                )

    def search(
        self,
        vector: list[float],
        top_k: int = 5,
        document_id: str | None = None,
    ) -> list[SearchHit]:
        query_filter = _document_filter(document_id) if document_id else None
        with _translate_errors():
            response = self._client.query_points(
                collection_name=self._collection,
                query=vector,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )

        hits: list[SearchHit] = []
        for point in response.points:
            payload = point.payload or {}
            hits.append(
                SearchHit(
                    score=point.score,
                    chunk=StoredChunk(
                        document_id=str(payload["document_id"]),
                        filename=str(payload["filename"]),
                        chunk_index=int(payload["chunk_index"]),
                        text=str(payload["text"]),
                    ),
                )
            )
        return hits

    def delete_document(self, document_id: str) -> None:
        with _translate_errors():
            self._client.delete(
                collection_name=self._collection,
                points_selector=models.FilterSelector(
                    filter=_document_filter(document_id)
                ),
            )


@lru_cache
def get_vector_store() -> VectorStore:
    """Build the store once (also used later as a FastAPI dependency)."""
    settings = get_settings()
    return QdrantVectorStore(
        client=QdrantClient(url=settings.qdrant_url),
        collection=settings.qdrant_collection,
        dimensions=settings.embedding_dimensions,
    )