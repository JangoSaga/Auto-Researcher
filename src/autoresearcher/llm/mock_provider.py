"""Mock provider — scripted, deterministic, zero-network.

Feed it a list of `LLMResponse` objects and it returns them in order. This is
what lets us unit-test the ReAct loop (tool dispatch, message threading, error
recovery, stopping conditions) without a key, a network, or nondeterminism.
It also records every call it received so tests can assert on what the loop sent.
"""

from __future__ import annotations

from autoresearcher.llm.base import LLMProvider, LLMResponse


class MockProvider(LLMProvider):
    name = "mock"

    def __init__(self, scripted_responses: list[LLMResponse | Exception] | None = None) -> None:
        self._responses = list(scripted_responses or [])
        self._i = 0
        # Recorded (messages, tools) tuples, one per chat() call — for assertions.
        self.calls: list[dict] = []

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        self.calls.append({"messages": list(messages), "tools": tools})
        if self._i >= len(self._responses):
            # Safety net: once the script is exhausted, emit a final answer so
            # loops always terminate instead of hanging on an empty script.
            return LLMResponse(content="[mock] script exhausted")
        resp = self._responses[self._i]
        self._i += 1
        # A scripted Exception is raised, not returned — this lets tests model
        # provider-side failures (e.g. ToolCallValidationError) deterministically.
        if isinstance(resp, Exception):
            raise resp
        return resp
