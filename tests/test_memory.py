import fakeredis
import pytest

from app.services.memory import ChatMessage, RedisChatMemory


@pytest.fixture
def client() -> fakeredis.FakeRedis:
    return fakeredis.FakeRedis(decode_responses=True)


def make_memory(client: fakeredis.FakeRedis, max_messages: int = 10) -> RedisChatMemory:
    return RedisChatMemory(client, ttl_seconds=3600, max_messages=max_messages)


def test_history_keeps_order(client: fakeredis.FakeRedis) -> None:
    memory = make_memory(client)
    memory.append("s1", ChatMessage("user", "hi"), ChatMessage("assistant", "hello"))
    memory.append("s1", ChatMessage("user", "bye"))
    assert [m.content for m in memory.get_history("s1")] == ["hi", "hello", "bye"]


def test_history_is_trimmed_to_newest_messages(client: fakeredis.FakeRedis) -> None:
    memory = make_memory(client, max_messages=4)
    for i in range(6):
        memory.append("s1", ChatMessage("user", f"m{i}"))
    assert [m.content for m in memory.get_history("s1")] == ["m2", "m3", "m4", "m5"]


def test_sessions_are_isolated(client: fakeredis.FakeRedis) -> None:
    memory = make_memory(client)
    memory.append("a", ChatMessage("user", "for a"))
    assert memory.get_history("b") == []


def test_ttl_is_set(client: fakeredis.FakeRedis) -> None:
    memory = make_memory(client)
    memory.append("s1", ChatMessage("user", "hi"))
    assert 0 < client.ttl("chat:s1") <= 3600


def test_clear_removes_session(client: fakeredis.FakeRedis) -> None:
    memory = make_memory(client)
    memory.append("s1", ChatMessage("user", "hi"))
    memory.clear("s1")
    assert memory.get_history("s1") == []


def test_corrupt_entries_are_skipped(client: fakeredis.FakeRedis) -> None:
    client.rpush("chat:s1", "not json", '{"role": "user", "content": "ok"}')
    assert [m.content for m in make_memory(client).get_history("s1")] == ["ok"]