"""HTTP endpoints for question answering and chat."""

import logging
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Response, status
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.session import get_db
from app.schemas.chat import (
    ChatMessageResponse,
    ChatRequest,
    ChatResponse,
    HistoryResponse,
)
from app.schemas.rag import AskRequest, AskResponse, SourceResponse
from app.services.booking import BookingError, BookingService
from app.services.booking_state import BookingStateStore, get_booking_state
from app.services.chat import ChatService
from app.services.embedding import (
    Embedder,
    EmbeddingError,
    EmbeddingRateLimitError,
    get_embedder,
)
from app.services.llm import LLM, LLMError, LLMRateLimitError, get_llm
from app.services.memory import ChatMemory, MemoryStoreError, get_memory
from app.services.rag import RagService, Source
from app.services.vector_store import VectorStore, VectorStoreError, get_vector_store

from app.db.models import Document

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])

SessionIdPath = Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]{1,64}$")]

def _require_document(db: Session, document_id: str | None) -> None:
    """Fail loudly instead of silently returning no results."""
    if document_id is not None and db.get(Document, document_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Document '{document_id}' not found.")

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
    except (
        EmbeddingError,
        LLMError,
        VectorStoreError,
        MemoryStoreError,
        BookingError,
    ) as exc:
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


def get_booking_service(
    llm: Annotated[LLM, Depends(get_llm)],
    state: Annotated[BookingStateStore, Depends(get_booking_state)],
    db: Annotated[Session, Depends(get_db)],
) -> BookingService:
    """Assemble the booking service from its dependencies."""
    return BookingService(llm, state, db, timezone=get_settings().app_timezone)


def get_chat_service(
    rag: Annotated[RagService, Depends(get_rag_service)],
    memory: Annotated[ChatMemory, Depends(get_memory)],
    booking: Annotated[BookingService, Depends(get_booking_service)],
) -> ChatService:
    """Assemble the chat service from its dependencies."""
    return ChatService(rag, memory, booking)


def _sources(sources: Sequence[Source]) -> list[SourceResponse]:
    return [
        SourceResponse(
            document_id=s.document_id,
            filename=s.filename,
            chunk_index=s.chunk_index,
            score=s.score,
            text=s.text,
        )
        for s in sources
    ]


@router.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask one question about the documents (no memory, no booking)",
)
def ask(
    body: AskRequest,
    rag: Annotated[RagService, Depends(get_rag_service)],
) -> AskResponse:
    with _map_upstream_errors():
        result = rag.answer(body.question, document_id=body.document_id, top_k=body.top_k)
    return AskResponse(answer=result.answer, sources=_sources(result.sources))


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Multi-turn conversation: document questions and interview booking",
)
def chat(
    body: ChatRequest,
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> ChatResponse:
    session_id = body.session_id or uuid.uuid4().hex
    with _map_upstream_errors():
        turn = service.reply(session_id, body.message, document_id=body.document_id)
    return ChatResponse(
        session_id=session_id,
        answer=turn.answer,
        intent=turn.intent,
        booking_id=turn.booking_id,
        sources=_sources(turn.sources),
    )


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