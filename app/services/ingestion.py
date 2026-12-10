"""The ingestion pipeline: extract, chunk, embed, store, record."""

import logging
import uuid
from pathlib import PurePath

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.models import Document
from app.services.chunking import ChunkStrategy, get_chunker
from app.services.embedding import Embedder
from app.services.extraction import EmptyDocumentError, extract_text
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


class IngestionService:
    """Runs the full ingestion pipeline for one uploaded file."""

    def __init__(
        self, db: Session, embedder: Embedder, vector_store: VectorStore
    ) -> None:
        self._db = db
        self._embedder = embedder
        self._vector_store = vector_store

    def ingest(
        self,
        filename: str,
        content: bytes,
        strategy: ChunkStrategy,
        chunk_size: int,
        chunk_overlap: int,
    ) -> Document:
        """Process a file and return its saved metadata record."""
        text = extract_text(filename, content)
        chunks = get_chunker(strategy, chunk_size, chunk_overlap).chunk(text)
        if not chunks:
            raise EmptyDocumentError("The document produced no chunks.")

        vectors = self._embedder.embed_documents(chunks)

        document = Document(
            id=str(uuid.uuid4()),
            filename=PurePath(filename).name[:255],
            strategy=strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunk_count=len(chunks),
            char_count=len(text),
        )

        self._vector_store.add_chunks(document.id, document.filename, chunks, vectors)
        try:
            self._db.add(document)
            self._db.commit()
        except SQLAlchemyError:
            # Keep both databases consistent: undo the vector insert.
            self._db.rollback()
            self._vector_store.delete_document(document.id)
            raise

        logger.info("Ingested %s as %s (%d chunks)", document.filename, document.id, len(chunks))
        return document