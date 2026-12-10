import pytest
from qdrant_client import QdrantClient

from app.services.vector_store import QdrantVectorStore


@pytest.fixture
def store() -> QdrantVectorStore:
    client = QdrantClient(":memory:")
    vector_store = QdrantVectorStore(client, collection="test", dimensions=3)
    vector_store.ensure_collection()
    return vector_store


def test_search_returns_closest_chunk_first(store: QdrantVectorStore) -> None:
    store.add_chunks(
        "doc1",
        "a.txt",
        ["about cats", "about cars"],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    hits = store.search([0.9, 0.1, 0.0], top_k=2)
    assert hits[0].chunk.text == "about cats"
    assert hits[0].chunk.filename == "a.txt"
    assert hits[0].chunk.chunk_index == 0
    assert hits[0].score > hits[1].score


def test_search_can_be_limited_to_one_document(store: QdrantVectorStore) -> None:
    store.add_chunks("doc1", "a.txt", ["from a"], [[1.0, 0.0, 0.0]])
    store.add_chunks("doc2", "b.txt", ["from b"], [[1.0, 0.0, 0.0]])
    hits = store.search([1.0, 0.0, 0.0], top_k=5, document_id="doc2")
    assert [h.chunk.text for h in hits] == ["from b"]


def test_adding_same_document_twice_does_not_duplicate(store: QdrantVectorStore) -> None:
    for _ in range(2):
        store.add_chunks("doc1", "a.txt", ["x"], [[1.0, 0.0, 0.0]])
    assert len(store.search([1.0, 0.0, 0.0], top_k=10)) == 1


def test_delete_document_removes_its_chunks(store: QdrantVectorStore) -> None:
    store.add_chunks("doc1", "a.txt", ["x"], [[1.0, 0.0, 0.0]])
    store.delete_document("doc1")
    assert store.search([1.0, 0.0, 0.0]) == []


def test_mismatched_lengths_are_rejected(store: QdrantVectorStore) -> None:
    with pytest.raises(ValueError):
        store.add_chunks("doc1", "a.txt", ["x", "y"], [[1.0, 0.0, 0.0]])