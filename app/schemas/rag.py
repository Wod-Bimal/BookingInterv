"""Request and response models for question answering."""

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    document_id: str | None = Field(
        default=None, description="Limit the search to one document."
    )
    top_k: int | None = Field(default=None, ge=1, le=10)


class SourceResponse(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]