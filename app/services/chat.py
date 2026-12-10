"""Conversation orchestration: booking flow or document Q&A, plus memory."""

from dataclasses import dataclass
from typing import Literal

from app.services.booking import BookingService
from app.services.memory import ChatMemory, ChatMessage
from app.services.rag import RagService, Source


@dataclass(frozen=True)
class ChatTurn:
    """The result of one chat message."""

    answer: str
    sources: list[Source]
    intent: Literal["question", "booking"]
    booking_id: int | None = None


class ChatService:
    """Handles one chat turn for a session."""

    def __init__(
        self, rag: RagService, memory: ChatMemory, booking: BookingService
    ) -> None:
        self._rag = rag
        self._memory = memory
        self._booking = booking

    def reply(
        self,
        session_id: str,
        message: str,
        document_id: str | None = None,
    ) -> ChatTurn:
        history = self._memory.get_history(session_id)
        draft = self._booking.get_draft(session_id)
        analysis = self._booking.analyze(message, draft)

        if self._booking.takes_over(analysis, draft):
            outcome = self._booking.handle(session_id, draft, analysis)
            turn = ChatTurn(outcome.reply, [], "booking", outcome.booking_id)
        else:
            result = self._rag.answer(message, document_id=document_id, history=history)
            answer = result.answer
            if draft is not None:  # a booking is half done: gently remind
                answer += self._booking.reminder(draft)
            turn = ChatTurn(answer, result.sources, "question")

        # Save only after success, so failed requests leave no half-turns.
        self._memory.append(
            session_id,
            ChatMessage(role="user", content=message),
            ChatMessage(role="assistant", content=turn.answer),
        )
        return turn

    def get_history(self, session_id: str) -> list[ChatMessage]:
        return self._memory.get_history(session_id)

    def clear(self, session_id: str) -> None:
        self._memory.clear(session_id)