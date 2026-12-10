"""Fake dependencies so tests never call Gemini."""


class FakeEmbedder:
    dimensions = 3

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]


class FakeLLM:
    """Records the prompt it received and returns a canned reply."""

    def __init__(self, reply: str = "Refunds take 5 days [1].") -> None:
        self.reply = reply
        self.prompts: list[str] = []
        self.system_instructions: list[str | None] = []

    def generate(self, prompt: str, system_instruction: str | None = None) -> str:
        self.prompts.append(prompt)
        self.system_instructions.append(system_instruction)
        return self.reply