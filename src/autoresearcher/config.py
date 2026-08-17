"""Typed configuration, loaded from environment / .env.

WHY a settings object instead of reading os.environ ad hoc:
- One typed, validated source of truth for every knob in the system.
- The .env <-> code boundary keeps secrets out of git and out of source.
- Swapping model providers becomes a single env var (LLM_PROVIDER), which is
  the foundation of the provider-agnostic agent design we build in Phase 1.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration. Field names map to UPPER_SNAKE env vars.

    e.g. the field `groq_api_key` is populated from the `GROQ_API_KEY` env var
    (matching is case-insensitive), or from a line in `.env`.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # tolerate unrelated env vars without crashing
    )

    # --- Provider selection --------------------------------------------------
    # Which backend the agent loop talks to: groq | ollama | google | mock.
    llm_provider: str = "groq"

    # --- Groq (primary) ------------------------------------------------------
    groq_api_key: str | None = None
    # Groq rotates its catalog; gpt-oss-120b is a capable tool-calling default
    # as of 2026. Override via GROQ_MODEL. gpt-oss-20b is a faster alternative.
    groq_model: str = "openai/gpt-oss-120b"

    # --- Ollama (local fallback) ---------------------------------------------
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"

    # --- Google AI Studio (optional fallback) --------------------------------
    google_api_key: str | None = None
    google_model: str = "gemini-2.0-flash"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance.

    Cached so we parse the environment once per process rather than on every
    call site. Tests that need a clean instance can construct Settings()
    directly with overrides.
    """
    return Settings()
