"""HTTP endpoints for document ingestion."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Document
from app.db.session import get_db
from app.schemas.documents import DocumentResponse
from app.services.chunking import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, ChunkStrategy
from app.services.embedding import (
    Embedder,
    EmbeddingError,
    EmbeddingRateLimitError,
    get_embedder,
)
from app.services.extraction import (
    CorruptFileError,
    EmptyDocumentError,
    UnsupportedFileTypeError,
)
from app.services.ingestion import IngestionService
from app.services.vector_store import VectorStore, VectorStoreError, get_vector_store

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ingestion"])


def get_ingestion_service(
    db: Annotated[Session, Depends(get_db)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
) -> IngestionService:
    """Assemble the service from its dependencies."""
    return IngestionService(db, embedder, vector_store)


@router.post(
    "/ingest",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a .pdf or .txt file and index it for search",
)
def ingest_document(
    file: Annotated[UploadFile, File(description="A .pdf or .txt file")],
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
    strategy: Annotated[
        ChunkStrategy, Query(description="Chunking strategy to apply")
    ] = "recursive",
    chunk_size: Annotated[int, Query(ge=100, le=4000)] = DEFAULT_CHUNK_SIZE,
    chunk_overlap: Annotated[
        int, Query(ge=0, le=1000, description="Used by the 'fixed' strategy only")
    ] = DEFAULT_OVERLAP,
) -> DocumentResponse:
    if chunk_overlap >= chunk_size:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "chunk_overlap must be smaller than chunk_size.",
        )

    max_bytes = get_settings().max_upload_mb * 1024 * 1024
    content = file.file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            f"File exceeds the {get_settings().max_upload_mb} MB limit.",
        )

    try:
        document = service.ingest(
            filename=file.filename or "",
            content=content,
            strategy=strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc)) from exc
    except (CorruptFileError, EmptyDocumentError) as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
    except EmbeddingRateLimitError as exc:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "The embedding service is rate limited. Please wait a minute and try again.",
            headers={"Retry-After": "60"},
        ) from exc
    except (EmbeddingError, VectorStoreError) as exc:
        logger.exception("Upstream failure during ingestion")
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            "An upstream service failed. Please try again.",
        ) from exc

    return DocumentResponse.model_validate(document)


@router.get("/documents", response_model=list[DocumentResponse])
def list_documents(db: Annotated[Session, Depends(get_db)]) -> list[Document]:
    """List all ingested documents, newest first."""
    return list(db.scalars(select(Document).order_by(Document.created_at.desc())))