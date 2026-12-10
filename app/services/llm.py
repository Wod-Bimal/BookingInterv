"""A thin wrapper around Gemini text generation."""

import logging
import time
from functools import lru_cache
from typing import Protocol

from google import genai
from google.genai import errors, types

from app.core.config import get_settings

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 503})


class LLMError(Exception):
    """Text generation failed."""


class LLMRateLimitError(LLMError):
    """The LLM provider's rate limit was hit and retries did not help."""


class LLM(Protocol):
    """Interface used by the rest of the app (easy to fake in tests)."""

    def generate(self, prompt: str, system_instruction: str | None = None) -> str:
        """Return the model's text reply to a prompt."""
        ...


class GeminiLLM:
    """LLM backed by the Gemini API."""

    def __init__(self, api_key: str, model: str, temperature: float = 0.2) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._temperature = temperature

    def generate(self, prompt: str, system_instruction: str | None = None) -> str:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=self._temperature,
                    ),
                )
            except errors.APIError as exc:
                if exc.code in RETRYABLE_STATUS_CODES and attempt < MAX_ATTEMPTS:
                    delay = 2**attempt * 2
                    logger.warning("Gemini error %s, retrying in %ss", exc.code, delay)
                    time.sleep(delay)
                    continue
                if exc.code == 429:
                    raise LLMRateLimitError("Gemini rate limit exceeded.") from exc
                raise LLMError(f"Gemini generation failed: {exc}") from exc

            text = response.text
            if not text:
                raise LLMError("Gemini returned no text (possibly blocked by safety filters).")
            return text.strip()
        raise LLMError("Gemini generation failed after retries.")  # unreachable


@lru_cache
def get_llm() -> LLM:
    """Build the LLM client once (also used as a FastAPI dependency)."""
    settings = get_settings()
    return GeminiLLM(api_key=settings.gemini_api_key, model=settings.generation_model)