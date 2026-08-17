"""Provider factory — the single place that maps a name to a provider.

`get_provider()` is the one-line switch the whole project is built around.
Adding a new backend means adding one branch here; nothing else changes.
"""

from __future__ import annotations

from autoresearcher.config import Settings, get_settings
from autoresearcher.llm.base import LLMProvider
from autoresearcher.llm.google_provider import GoogleProvider
from autoresearcher.llm.groq_provider import GroqProvider
from autoresearcher.llm.mock_provider import MockProvider
from autoresearcher.llm.ollama_provider import OllamaProvider

_BUILDERS = {
    "groq": GroqProvider,
    "ollama": OllamaProvider,
    "google": GoogleProvider,
}


def get_provider(name: str | None = None, settings: Settings | None = None) -> LLMProvider:
    """Return a provider by name, defaulting to Settings.llm_provider.

    `name` (from a CLI flag) overrides the configured default, which is how the
    user flips Groq -> Ollama for a heavy offline run without touching .env.
    """
    settings = settings or get_settings()
    resolved = (name or settings.llm_provider).lower()

    if resolved == "mock":
        return MockProvider()

    builder = _BUILDERS.get(resolved)
    if builder is None:
        known = ["mock", *_BUILDERS.keys()]
        raise ValueError(f"Unknown LLM provider {resolved!r}. Known: {known}")
    return builder(settings)
