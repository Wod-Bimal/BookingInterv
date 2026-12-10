"""Conversation orchestration: load history, answer, save history."""

from app.services.memory import ChatMemory, ChatMessage
from app.services.rag import RagAnswer, RagService


class ChatService:
    """Handles one chat turn for a session."""

    def __init__(self, rag: RagService, memory: ChatMemory) -> None:
        self._rag = rag
        self._memory = memory

    def reply(
        self,
        session_id: str,
        message: str,
        document_id: str | None = None,
    ) -> RagAnswer:
        history = self._memory.get_history(session_id)
        result = self._rag.answer(message, document_id=document_id, history=history)
        # Save only after success, so failed requests leave no half-turns.
        self._memory.append(
            session_id,
            ChatMessage(role="user", content=message),
            ChatMessage(role="assistant", content=result.answer),
        )
        return result

    def get_history(self, session_id: str) -> list[ChatMessage]:
        return self._memory.get_history(session_id)

    def clear(self, session_id: str) -> None:
        self._memory.clear(session_id)