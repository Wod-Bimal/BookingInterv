from fastapi.testclient import TestClient

from app.api.chat import get_chat_service
from app.main import create_app
from tests.fakes import build_harness


def test_first_message_skips_the_rewrite() -> None:
    h = build_harness("answer")
    turn = h.chat.reply("s1", "What is the refund policy?")
    assert turn.intent == "question"
    assert len(h.llm.prompts) == 1  # only the answer call, no rewrite
    assert h.embedder.queries == ["What is the refund policy?"]
    assert [m.role for m in h.memory.get_history("s1")] == ["user", "assistant"]


def test_follow_up_is_rewritten_before_searching() -> None:
    replies = ["Refunds take 5 days [1].", "How long does a refund take?", "5 days [1]."]
    h = build_harness(replies)

    h.chat.reply("s1", "What is the refund policy?")
    h.chat.reply("s1", "How long does it take?")

    assert h.embedder.queries == [
        "What is the refund policy?",
        "How long does a refund take?",
    ]
    rewrite_prompt, answer_prompt = h.llm.prompts[1], h.llm.prompts[2]
    assert "How long does it take?" in rewrite_prompt
    assert "<conversation>" in answer_prompt
    assert len(h.memory.get_history("s1")) == 4


def test_empty_rewrite_falls_back_to_original() -> None:
    h = build_harness(["first", "", "second"])
    h.chat.reply("s1", "What is the refund policy?")
    h.chat.reply("s1", "How long does it take?")
    assert h.embedder.queries[1] == "How long does it take?"


def test_sessions_do_not_share_history() -> None:
    h = build_harness("answer")
    h.chat.reply("s1", "first question")
    h.chat.reply("s2", "second question")
    assert len(h.llm.prompts) == 2  # s2 had no history, so no rewrite call


def test_chat_endpoints() -> None:
    h = build_harness("Hello [1].")
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: h.chat
    client = TestClient(app)

    first = client.post("/chat", json={"message": "What is the refund policy?"})
    assert first.status_code == 200
    body = first.json()
    assert body["intent"] == "question"
    assert body["booking_id"] is None
    session_id = body["session_id"]
    assert len(session_id) == 32  # generated for us

    history = client.get(f"/chat/{session_id}/history").json()
    assert [m["role"] for m in history["messages"]] == ["user", "assistant"]

    assert client.delete(f"/chat/{session_id}").status_code == 204
    assert client.get(f"/chat/{session_id}/history").json()["messages"] == []


def test_invalid_session_id_is_rejected() -> None:
    client = TestClient(create_app())
    response = client.post("/chat", json={"message": "hi", "session_id": "bad id!"})
    assert response.status_code == 422