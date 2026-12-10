"""HTTP endpoints for question answering and chat."""

import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Response, status

from app.core.config import get_settings
from app.schemas.chat import (
    ChatMessageResponse,
    ChatRequest,
    ChatResponse,
    HistoryResponse,
)
from app.schemas.rag import AskRequest, AskResponse, SourceResponse
from app.services.chat import ChatService
from app.services.embedding import (
    Embedder,
    EmbeddingError,
    EmbeddingRateLimitError,
    get_embedder,
)
from app.services.llm import LLM, LLMError, LLMRateLimitError, get_llm
from app.services.memory import ChatMemory, MemoryStoreError, get_memory
from app.services.rag import RagAnswer, RagService
from app.services.vector_store import VectorStore, VectorStoreError, get_vector_store

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])

SessionIdPath = Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]{1,64}$")]


@contextmanager
def _map_upstream_errors() -> Iterator[None]:
    """Translate service-layer errors into proper HTTP errors."""
    try:
        yield
    except (EmbeddingRateLimitError, LLMRateLimitError) as exc:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "The AI service is rate limited. Please wait a minute and try again.",
            headers={"Retry-After": "60"},
        ) from exc
    except (EmbeddingError, LLMError, VectorStoreError, MemoryStoreError) as exc:
        logger.exception("Upstream failure")
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            "An upstream service failed. Please try again.",
        ) from exc


def get_rag_service(
    embedder: Annotated[Embedder, Depends(get_embedder)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    llm: Annotated[LLM, Depends(get_llm)],
) -> RagService:
    """Assemble the RAG service from its dependencies."""
    return RagService(embedder, vector_store, llm, top_k=get_settings().rag_top_k)


def get_chat_service(
    rag: Annotated[RagService, Depends(get_rag_service)],
    memory: Annotated[ChatMemory, Depends(get_memory)],
) -> ChatService:
    """Assemble the chat service from its dependencies."""
    return ChatService(rag, memory)


def _sources(result: RagAnswer) -> list[SourceResponse]:
    return [
        SourceResponse(
            document_id=s.document_id,
            filename=s.filename,
            chunk_index=s.chunk_index,
            score=s.score,
            text=s.text,
        )
        for s in result.sources
    ]


@router.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask one question about the documents (no memory)",
)
def ask(
    body: AskRequest,
    rag: Annotated[RagService, Depends(get_rag_service)],
) -> AskResponse:
    with _map_upstream_errors():
        result = rag.answer(body.question, document_id=body.document_id, top_k=body.top_k)
    return AskResponse(answer=result.answer, sources=_sources(result))


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Multi-turn conversation about the documents",
)
def chat(
    body: ChatRequest,
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> ChatResponse:
    session_id = body.session_id or uuid.uuid4().hex
    with _map_upstream_errors():
        result = service.reply(session_id, body.message, document_id=body.document_id)
    return ChatResponse(session_id=session_id, answer=result.answer, sources=_sources(result))


@router.get(
    "/chat/{session_id}/history",
    response_model=HistoryResponse,
    summary="Show the stored messages of a session",
)
def chat_history(
    session_id: SessionIdPath,
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> HistoryResponse:
    with _map_upstream_errors():
        messages = service.get_history(session_id)
    return HistoryResponse(
        session_id=session_id,
        messages=[ChatMessageResponse(role=m.role, content=m.content) for m in messages],
    )


@router.delete(
    "/chat/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Forget a session",
)
def clear_chat(
    session_id: SessionIdPath,
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> Response:
    with _map_upstream_errors():
        service.clear(session_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)