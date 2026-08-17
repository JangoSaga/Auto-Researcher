"""Phase 0 smoke tests: prove the scaffold is importable and config is sane.

These are deliberately trivial. Their job is to fail loudly if the package
layout, install, or settings wiring breaks — a fast tripwire for CI later.
"""

from autoresearcher import __version__
from autoresearcher.config import Settings


def test_package_version():
    assert __version__ == "0.1.0"


def test_settings_defaults():
    # _env_file=None isolates the test from any local .env so defaults are asserted.
    s = Settings(_env_file=None)
    assert s.llm_provider == "groq"
    assert s.groq_model  # non-empty default
    assert s.ollama_host.startswith("http")


def test_env_var_override(monkeypatch):
    # Prove the env -> field mapping works: LLM_PROVIDER env var wins.
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    s = Settings(_env_file=None)
    assert s.llm_provider == "ollama"
