import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.api.chat import get_rag_service
from app.main import create_app
from app.services.rag import NO_DOCUMENTS_ANSWER, RagService, build_prompt
from app.services.vector_store import QdrantVectorStore, SearchHit, StoredChunk
from tests.fakes import FakeEmbedder, FakeLLM


@pytest.fixture
def store() -> QdrantVectorStore:
    vector_store = QdrantVectorStore(QdrantClient(":memory:"), "test", dimensions=3)
    vector_store.ensure_collection()
    return vector_store


def test_build_prompt_numbers_excerpts_and_includes_question() -> None:
    hits = [
        SearchHit(0.9, StoredChunk("d1", "policy.txt", 0, "Refunds take 5 days.")),
        SearchHit(0.8, StoredChunk("d1", "policy.txt", 1, "Shipping is free.")),
    ]
    prompt = build_prompt("How long is a refund?", hits)
    assert "[1] (source: policy.txt, chunk 0)" in prompt
    assert "[2] (source: policy.txt, chunk 1)" in prompt
    assert "Refunds take 5 days." in prompt
    assert prompt.endswith("Question: How long is a refund?")


def test_answer_returns_reply_and_sources(store: QdrantVectorStore) -> None:
    store.add_chunks("d1", "policy.txt", ["Refunds take 5 days."], [[1.0, 0.0, 0.0]])
    llm = FakeLLM()
    rag = RagService(FakeEmbedder(), store, llm)

    result = rag.answer("How long is a refund?")

    assert result.answer == "Refunds take 5 days [1]."
    assert [s.filename for s in result.sources] == ["policy.txt"]
    assert "Refunds take 5 days." in llm.prompts[0]
    assert llm.system_instructions[0] is not None  # the rules were sent


def test_empty_store_skips_the_llm(store: QdrantVectorStore) -> None:
    llm = FakeLLM()
    result = RagService(FakeEmbedder(), store, llm).answer("Anything?")
    assert result.answer == NO_DOCUMENTS_ANSWER
    assert result.sources == []
    assert llm.prompts == []  # no wasted API call


def test_document_filter_is_applied(store: QdrantVectorStore) -> None:
    store.add_chunks("d1", "a.txt", ["from a"], [[1.0, 0.0, 0.0]])
    store.add_chunks("d2", "b.txt", ["from b"], [[1.0, 0.0, 0.0]])
    result = RagService(FakeEmbedder(), store, FakeLLM()).answer("q", document_id="d2")
    assert [s.filename for s in result.sources] == ["b.txt"]


def test_ask_endpoint(store: QdrantVectorStore) -> None:
    store.add_chunks("d1", "policy.txt", ["Refunds take 5 days."], [[1.0, 0.0, 0.0]])
    app = create_app()
    app.dependency_overrides[get_rag_service] = lambda: RagService(
        FakeEmbedder(), store, FakeLLM()
    )
    client = TestClient(app)

    response = client.post("/ask", json={"question": "How long is a refund?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Refunds take 5 days [1]."
    assert body["sources"][0]["filename"] == "policy.txt"


def test_ask_rejects_empty_question() -> None:
    client = TestClient(create_app())
    assert client.post("/ask", json={"question": ""}).status_code == 422