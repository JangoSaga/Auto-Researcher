"""Tests for the deterministic tool implementations.

Tools are the testable, network-optional seams of the agent, so we cover their
logic directly (the LLM-in-the-loop behavior is exercised via the mock in
test_agent.py, and end-to-end quality lands in the Phase 6 eval harness).
"""

from autoresearcher.tools import default_tools
from autoresearcher.tools.calculator import calculate
from autoresearcher.tools.datetime_tool import current_datetime


def test_calculator_basic():
    assert calculate("2 * (3 + 4)") == "14"
    assert calculate("2 ** 10") == "1024"


def test_calculator_rejects_code_injection():
    # eval() would execute this; our AST whitelist must refuse it.
    out = calculate("__import__('os').system('echo hi')")
    assert out.startswith("ERROR")


def test_calculator_handles_bad_expression():
    assert calculate("2 +").startswith("ERROR")


def test_datetime_format():
    out = current_datetime()
    # e.g. "2026-08-17 12:00:00 UTC, Monday"
    assert "UTC" in out
    assert out[:4].isdigit()  # leading year


def test_default_registry_has_three_tools():
    reg = default_tools()
    assert set(reg.names()) == {"web_search", "calculator", "get_current_datetime"}
    # Every tool must render a valid OpenAI schema.
    for spec in reg.specs():
        assert spec["type"] == "function"
        assert "name" in spec["function"]
        assert spec["function"]["parameters"]["type"] == "object"
