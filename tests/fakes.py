"""Fake dependencies so tests never call Gemini or Redis."""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TypeVar

from pydantic import BaseModel
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.models import Base
from app.services.booking import BookingService, Intent, MessageAnalysis
from app.services.booking_state import BookingDraft
from app.services.chat import ChatService
from app.services.memory import ChatMessage
from app.services.rag import RagService
from app.services.vector_store import QdrantVectorStore

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class FakeEmbedder:
    dimensions = 3

    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [1.0, 0.0, 0.0]


def analysis(
    intent: Intent = "question",
    name: str | None = None,
    email: str | None = None,
    interview_date: str | None = None,
    interview_time: str | None = None,
) -> MessageAnalysis:
    """Shortcut to build a MessageAnalysis (all fields default to None)."""
    return MessageAnalysis(
        intent=intent,
        name=name,
        email=email,
        interview_date=interview_date,
        interview_time=interview_time,
    )


class FakeLLM:
    """Canned text replies and canned message analyses, both returned in order."""

    def __init__(
        self,
        reply: str | list[str] = "Refunds take 5 days [1].",
        analyses: list[MessageAnalysis] | None = None,
    ) -> None:
        self._replies = [reply] if isinstance(reply, str) else list(reply)
        self._analyses = analyses or [analysis()]
        self._calls = 0
        self._structured_calls = 0
        self.prompts: list[str] = []
        self.structured_prompts: list[str] = []
        self.system_instructions: list[str | None] = []

    def generate(self, prompt: str, system_instruction: str | None = None) -> str:
        self.prompts.append(prompt)
        self.system_instructions.append(system_instruction)
        reply = self._replies[min(self._calls, len(self._replies) - 1)]
        self._calls += 1
        return reply

    def generate_structured(
        self,
        prompt: str,
        schema: type[SchemaT],
        system_instruction: str | None = None,
    ) -> SchemaT:
        self.structured_prompts.append(prompt)
        current = self._analyses[min(self._structured_calls, len(self._analyses) - 1)]
        self._structured_calls += 1
        return schema.model_validate(current.model_dump())


class InMemoryChatMemory:
    """Same interface as RedisChatMemory, stored in a dict."""

    def __init__(self) -> None:
        self.sessions: dict[str, list[ChatMessage]] = {}

    def get_history(self, session_id: str) -> list[ChatMessage]:
        return list(self.sessions.get(session_id, []))

    def append(self, session_id: str, *messages: ChatMessage) -> None:
        self.sessions.setdefault(session_id, []).extend(messages)

    def clear(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)


class InMemoryBookingState:
    """Same interface as RedisBookingState, stored in a dict."""

    def __init__(self) -> None:
        self.drafts: dict[str, BookingDraft] = {}

    def get(self, session_id: str) -> BookingDraft | None:
        return self.drafts.get(session_id)

    def save(self, session_id: str, draft: BookingDraft) -> None:
        self.drafts[session_id] = draft

    def clear(self, session_id: str) -> None:
        self.drafts.pop(session_id, None)


def make_session() -> Session:
    """A throwaway in-memory SQLite session with all tables created."""
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)()


@dataclass
class ChatHarness:
    """A fully wired ChatService with fakes, plus handles to inspect them."""

    chat: ChatService
    session: Session
    booking_state: InMemoryBookingState
    memory: InMemoryChatMemory
    embedder: FakeEmbedder
    llm: FakeLLM


def build_harness(
    replies: str | list[str] = "Refunds take 5 days [1].",
    analyses: list[MessageAnalysis] | None = None,
) -> ChatHarness:
    """'Today' is fixed at Thursday 2026-12-10, and one document chunk is stored."""
    store = QdrantVectorStore(QdrantClient(":memory:"), "test", dimensions=3)
    store.ensure_collection()
    store.add_chunks("d1", "policy.txt", ["Refunds take 5 days."], [[1.0, 0.0, 0.0]])

    embedder, llm = FakeEmbedder(), FakeLLM(replies, analyses)
    session, state, memory = make_session(), InMemoryBookingState(), InMemoryChatMemory()
    booking = BookingService(
        llm,
        state,
        session,
        timezone="UTC",
        clock=lambda: datetime(2026, 12, 10, 9, 0, tzinfo=UTC),
    )
    chat = ChatService(RagService(embedder, store, llm), memory, booking)
    return ChatHarness(chat, session, state, memory, embedder, llm)