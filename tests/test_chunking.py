import pytest

from app.services.chunking import FixedSizeChunker, RecursiveChunker, get_chunker


def test_fixed_chunks_overlap() -> None:
    text = "0123456789" * 100  # 1000 chars, no spaces
    chunks = FixedSizeChunker(chunk_size=100, overlap=20).chunk(text)
    assert chunks[0][-20:] == chunks[1][:20]
    assert all(len(c) <= 100 for c in chunks)


def test_fixed_covers_whole_text() -> None:
    text = "a" * 1200
    chunks = FixedSizeChunker(chunk_size=500, overlap=50).chunk(text)
    assert len(chunks) == 3
    assert len(chunks[-1]) == 300


def test_fixed_rejects_bad_overlap() -> None:
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=100, overlap=100)


def test_recursive_splits_on_paragraphs() -> None:
    text = "First paragraph here.\n\nSecond paragraph here."
    chunks = RecursiveChunker(chunk_size=25).chunk(text)
    assert chunks == ["First paragraph here.", "Second paragraph here."]


def test_recursive_respects_size_limit() -> None:
    text = "Sentence number one. " * 100
    chunks = RecursiveChunker(chunk_size=100).chunk(text)
    assert all(len(c) <= 100 for c in chunks)
    assert all(c.endswith(".") for c in chunks)


def test_recursive_hard_cuts_very_long_word() -> None:
    chunks = RecursiveChunker(chunk_size=100).chunk("x" * 250)
    assert [len(c) for c in chunks] == [100, 100, 50]


@pytest.mark.parametrize("strategy", ["fixed", "recursive"])
def test_empty_text_gives_no_chunks(strategy: str) -> None:
    assert get_chunker(strategy).chunk("  \n ") == []  # type: ignore[arg-type]


def test_factory_rejects_unknown_strategy() -> None:
    with pytest.raises(ValueError):
        get_chunker("magic")  # type: ignore[arg-type]