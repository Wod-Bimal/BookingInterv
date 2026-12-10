"""Request and response models for document endpoints."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.services.chunking import ChunkStrategy


class DocumentResponse(BaseModel):
    """What the API returns about an ingested document."""

    model_config = ConfigDict(from_attributes=True)  # build from SQLAlchemy objects

    id: str
    filename: str
    strategy: ChunkStrategy
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    char_count: int
    created_at: datetime