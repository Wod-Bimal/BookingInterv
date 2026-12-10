"""HTTP endpoints for question answering."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.config import get_settings
from app.schemas.rag import AskRequest, AskResponse, SourceResponse
from app.services.embedding import (
    Embedder,
    EmbeddingError,
    EmbeddingRateLimitError,
    get_embedder,
)
from app.services.llm import LLM, LLMError, LLMRateLimitError, get_llm
from app.services.rag import RagService
from app.services.vector_store import VectorStore, VectorStoreError, get_vector_store

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])


def get_rag_service(
    embedder: Annotated[Embedder, Depends(get_embedder)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    llm: Annotated[LLM, Depends(get_llm)],
) -> RagService:
    """Assemble the RAG service from its dependencies."""
    return RagService(embedder, vector_store, llm, top_k=get_settings().rag_top_k)


@router.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask one question about the documents (no memory)",
)
def ask(
    body: AskRequest,
    rag: Annotated[RagService, Depends(get_rag_service)],
) -> AskResponse:
    try:
        result = rag.answer(body.question, document_id=body.document_id, top_k=body.top_k)
    except (EmbeddingRateLimitError, LLMRateLimitError) as exc:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "The AI service is rate limited. Please wait a minute and try again.",
            headers={"Retry-After": "60"},
        ) from exc
    except (EmbeddingError, LLMError, VectorStoreError) as exc:
        logger.exception("Upstream failure while answering")
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            "An upstream service failed. Please try again.",
        ) from exc

    return AskResponse(
        answer=result.answer,
        sources=[
            SourceResponse(
                document_id=s.document_id,
                filename=s.filename,
                chunk_index=s.chunk_index,
                score=s.score,
                text=s.text,
            )
            for s in result.sources
        ],
    )