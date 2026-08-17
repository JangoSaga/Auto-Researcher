"""Ollama provider — local, offline, unlimited fallback.

Ollama serves an OpenAI-compatible API at `${OLLAMA_HOST}/v1`. Tool calling
requires a tool-capable model (e.g. llama3.1, qwen2.5); tiny models will answer
but call tools unreliably. The SDK requires a non-empty api_key, so we pass a
dummy value that Ollama ignores.
"""

from __future__ import annotations

from autoresearcher.config import Settings
from autoresearcher.llm.openai_compat import OpenAICompatProvider


class OllamaProvider(OpenAICompatProvider):
    def __init__(self, settings: Settings) -> None:
        base_url = settings.ollama_host.rstrip("/") + "/v1"
        super().__init__(
            name="ollama",
            base_url=base_url,
            api_key="ollama",  # placeholder; Ollama does not check it
            model=settings.ollama_model,
        )
