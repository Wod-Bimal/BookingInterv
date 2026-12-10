import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.api.chat import get_chat_service
from app.main import create_app
from app.services.chat import ChatService
from app.services.rag import RagService
from app.services.vector_store import QdrantVectorStore
from tests.fakes import FakeEmbedder, FakeLLM, InMemoryChatMemory


@pytest.fixture
def store() -> QdrantVectorStore:
    vector_store = QdrantVectorStore(QdrantClient(":memory:"), "test", dimensions=3)
    vector_store.ensure_collection()
    vector_store.add_chunks("d1", "policy.txt", ["Refunds take 5 days."], [[1.0, 0.0, 0.0]])
    return vector_store


def make_service(
    store: QdrantVectorStore, replies: str | list[str]
) -> tuple[ChatService, FakeEmbedder, FakeLLM, InMemoryChatMemory]:
    embedder, llm, memory = FakeEmbedder(), FakeLLM(replies), InMemoryChatMemory()
    return ChatService(RagService(embedder, store, llm), memory), embedder, llm, memory


def test_first_message_skips_the_rewrite(store: QdrantVectorStore) -> None:
    service, embedder, llm, memory = make_service(store, "answer")
    service.reply("s1", "What is the refund policy?")
    assert len(llm.prompts) == 1  # only the answer call
    assert embedder.queries == ["What is the refund policy?"]
    assert [m.role for m in memory.get_history("s1")] == ["user", "assistant"]


def test_follow_up_is_rewritten_before_searching(store: QdrantVectorStore) -> None:
    replies = ["Refunds take 5 days [1].", "How long does a refund take?", "5 days [1]."]
    service, embedder, llm, memory = make_service(store, replies)

    service.reply("s1", "What is the refund policy?")
    service.reply("s1", "How long does it take?")

    assert embedder.queries == [
        "What is the refund policy?",
        "How long does a refund take?",  # the rewritten query was searched
    ]
    rewrite_prompt, answer_prompt = llm.prompts[1], llm.prompts[2]
    assert "refund policy" in rewrite_prompt
    assert "How long does it take?" in rewrite_prompt
    assert "<conversation>" in answer_prompt
    assert "Refunds take 5 days [1]." in answer_prompt  # earlier answer is in context
    assert len(memory.get_history("s1")) == 4


def test_empty_rewrite_falls_back_to_original(store: QdrantVectorStore) -> None:
    service, embedder, _, _ = make_service(store, ["first", "", "second"])
    service.reply("s1", "What is the refund policy?")
    service.reply("s1", "How long does it take?")
    assert embedder.queries[1] == "How long does it take?"


def test_sessions_do_not_share_history(store: QdrantVectorStore) -> None:
    service, _, llm, _ = make_service(store, "answer")
    service.reply("s1", "first question")
    service.reply("s2", "second question")
    assert len(llm.prompts) == 2  # s2 had no history, so no rewrite call


def test_chat_endpoints(store: QdrantVectorStore) -> None:
    service, _, _, _ = make_service(store, "Hello [1].")
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: service
    client = TestClient(app)

    first = client.post("/chat", json={"message": "What is the refund policy?"})
    assert first.status_code == 200
    session_id = first.json()["session_id"]
    assert len(session_id) == 32  # generated for us

    history = client.get(f"/chat/{session_id}/history").json()
    assert [m["role"] for m in history["messages"]] == ["user", "assistant"]

    assert client.delete(f"/chat/{session_id}").status_code == 204
    assert client.get(f"/chat/{session_id}/history").json()["messages"] == []


def test_invalid_session_id_is_rejected() -> None:
    client = TestClient(create_app())
    response = client.post("/chat", json={"message": "hi", "session_id": "bad id!"})
    assert response.status_code == 422