

"""Fake dependencies so tests never call Gemini or Redis."""

from app.services.memory import ChatMessage


class FakeEmbedder:
    dimensions = 3

    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [1.0, 0.0, 0.0]


class FakeLLM:
    """Returns canned replies in order (the last one repeats) and records prompts."""

    def __init__(self, reply: str | list[str] = "Refunds take 5 days [1].") -> None:
        self._replies = [reply] if isinstance(reply, str) else list(reply)
        self._calls = 0
        self.prompts: list[str] = []
        self.system_instructions: list[str | None] = []

    def generate(self, prompt: str, system_instruction: str | None = None) -> str:
        self.prompts.append(prompt)
        self.system_instructions.append(system_instruction)
        reply = self._replies[min(self._calls, len(self._replies) - 1)]
        self._calls += 1
        return reply


class InMemoryChatMemory:
    """Same interface as RedisChatMemory, stored in a dict."""

    def __init__(self) -> None:
        self.sessions: dict[str, list[ChatMessage]] = {}

    def get_history(self, session_id: str) -> list[ChatMessage]:
        return list(self.sessions.get(session_id, []))

    def append(self, session_id: str, *messages: ChatMessage) -> None:
        self.sessions.setdefault(session_id, []).extend(messages)

    def clear(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)