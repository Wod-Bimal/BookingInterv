"""Text chunking strategies behind a common interface."""

import re
from dataclasses import dataclass
from typing import Literal, Protocol

ChunkStrategy = Literal["fixed", "recursive"]

DEFAULT_CHUNK_SIZE = 500  # characters
DEFAULT_OVERLAP = 50  # characters (fixed strategy only)


class Chunker(Protocol):
    """Anything with a chunk() method can be used as a chunker."""

    def chunk(self, text: str) -> list[str]:
        """Split text into a list of non-empty chunks."""
        ...


@dataclass(frozen=True)
class FixedSizeChunker:
    """Cut text every `chunk_size` characters, overlapping by `overlap`."""

    chunk_size: int = DEFAULT_CHUNK_SIZE
    overlap: int = DEFAULT_OVERLAP

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if not 0 <= self.overlap < self.chunk_size:
            raise ValueError("overlap must be >= 0 and smaller than chunk_size.")

    def chunk(self, text: str) -> list[str]:
        chunks: list[str] = []
        step = self.chunk_size - self.overlap
        for start in range(0, len(text), step):
            piece = text[start : start + self.chunk_size].strip()
            if piece:
                chunks.append(piece)
            if start + self.chunk_size >= len(text):
                break  # this chunk already reached the end
        return chunks


# Regex split points, from the biggest boundary to the smallest.
_SEPARATORS: tuple[str, ...] = (
    r"\n\s*\n",  # paragraph break (blank line)
    r"\n",  # line break
    r"(?<=[.!?])\s+",  # sentence end (keeps the punctuation)
    r"\s+",  # any whitespace (word boundary)
)


@dataclass(frozen=True)
class RecursiveChunker:
    """Split on paragraphs, then sentences, then words; pack up to `chunk_size`."""

    chunk_size: int = DEFAULT_CHUNK_SIZE

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")

    def chunk(self, text: str) -> list[str]:
        pieces = self._split(text.strip(), _SEPARATORS)
        return self._pack(pieces)

    def _split(self, text: str, separators: tuple[str, ...]) -> list[str]:
        """Break text into pieces that are each <= chunk_size."""
        if len(text) <= self.chunk_size:
            return [text] if text else []
        if not separators:
            # Last resort: a single "word" is longer than the limit.
            return [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
            ]
        pieces: list[str] = []
        for part in re.split(separators[0], text):
            pieces.extend(self._split(part.strip(), separators[1:]))
        return pieces

    def _pack(self, pieces: list[str]) -> list[str]:
        """Greedily join small pieces so chunks are as full as possible."""
        chunks: list[str] = []
        current = ""
        for piece in pieces:
            candidate = f"{current} {piece}" if current else piece
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                chunks.append(current)
                current = piece
        if current:
            chunks.append(current)
        return chunks


def get_chunker(
    strategy: ChunkStrategy,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> Chunker:
    """Return the chunker for the requested strategy."""
    if strategy == "fixed":
        return FixedSizeChunker(chunk_size=chunk_size, overlap=overlap)
    if strategy == "recursive":
        return RecursiveChunker(chunk_size=chunk_size)
    raise ValueError(f"Unknown chunking strategy: {strategy!r}")