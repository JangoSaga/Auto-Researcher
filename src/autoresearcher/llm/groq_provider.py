"""Groq provider — the primary backend (free tier, fast, reliable tool-calling)."""

from __future__ import annotations

from autoresearcher.config import Settings
from autoresearcher.llm.openai_compat import OpenAICompatProvider


class GroqProvider(OpenAICompatProvider):
    def __init__(self, settings: Settings) -> None:
        if not settings.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. Add it to .env, or switch LLM_PROVIDER "
                "to 'ollama' or 'mock'."
            )
        super().__init__(
            name="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key=settings.groq_api_key,
            model=settings.groq_model,
        )
