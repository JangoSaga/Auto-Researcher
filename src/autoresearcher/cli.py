"""Placeholder CLI entrypoint.

Phase 0 only proves the scaffold is wired end to end: package installs,
config loads, console script runs. The real ReAct agent loop lands in Phase 1
and will be dispatched from here.
"""

from __future__ import annotations

from autoresearcher import __version__
from autoresearcher.config import get_settings


def main() -> None:
    settings = get_settings()
    print(f"AutoResearcher v{__version__} — scaffold is alive.")
    print(f"  Default LLM provider : {settings.llm_provider}")
    print(f"  Groq model           : {settings.groq_model}")
    print(f"  Groq key present     : {bool(settings.groq_api_key)}")
    print(f"  Ollama host          : {settings.ollama_host}")
    print("\nNext: Phase 1 wires the ReAct agent loop into this entrypoint.")


if __name__ == "__main__":
    main()
