"""Request and response models for the chat endpoints."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.schemas.rag import SourceResponse

SessionId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=2000)
    session_id: SessionId | None = Field(
        default=None,
        description="Reuse the same id to continue a conversation. Omit to start a new one.",
    )
    document_id: str | None = Field(
        default=None, description="Limit the search to one document."
    )


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    intent: Literal["question", "booking"]
    booking_id: int | None = None
    sources: list[SourceResponse]


class ChatMessageResponse(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[ChatMessageResponse]