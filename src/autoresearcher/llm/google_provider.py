"""Google AI Studio provider — optional second free-tier fallback (Gemini Flash).

Google exposes an OpenAI-compatible endpoint, so it slots into the same base
class. Kept as a fallback option for the Phase 7 provider chain.
"""

from __future__ import annotations

from autoresearcher.config import Settings
from autoresearcher.llm.openai_compat import OpenAICompatProvider


class GoogleProvider(OpenAICompatProvider):
    def __init__(self, settings: Settings) -> None:
        if not settings.google_api_key:
            raise ValueError(
                "GOOGLE_API_KEY is not set. Add it to .env, or use a different provider."
            )
        super().__init__(
            name="google",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=settings.google_api_key,
            model=settings.google_model,
        )
