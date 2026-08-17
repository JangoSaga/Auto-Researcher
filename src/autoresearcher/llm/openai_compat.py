"""Shared implementation for OpenAI-compatible chat endpoints.

Groq, Ollama, and Google AI Studio all expose an OpenAI-style
`/chat/completions` API with tool calling. That shared wire protocol is what
lets three "integrations" collapse into one implementation that differs only in
base_url + api_key + model. This is the concrete payoff of provider-agnostic
design: less code, and a fallback chain that's trivial to build.
"""

from __future__ import annotations

from openai import BadRequestError, OpenAI

from autoresearcher.llm.base import (
    LLMProvider,
    LLMResponse,
    ToolCall,
    ToolCallValidationError,
)


def _is_tool_use_failed(exc: BadRequestError) -> bool:
    """Detect the 'model emitted an invalid tool call' flavor of HTTP 400.

    Distinguished from other 400s (bad model id, malformed request) so we only
    trigger self-correction for the recoverable case.
    """
    code = getattr(exc, "code", None)
    if code == "tool_use_failed":
        return True
    return "tool_use_failed" in str(exc)


class OpenAICompatProvider(LLMProvider):
    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 60.0,
    ) -> None:
        self.name = name
        self.model = model
        # The OpenAI SDK is just an HTTP client here; base_url points it at
        # whichever backend we're using. `timeout` is our first reliability knob
        # (expanded into retries/fallback in Phase 7).
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            # "auto" lets the model decide whether to call a tool or answer —
            # exactly the reason/act choice the ReAct loop hinges on.
            kwargs["tool_choice"] = "auto"

        try:
            completion = self._client.chat.completions.create(**kwargs)
        except BadRequestError as exc:
            if _is_tool_use_failed(exc):
                raise ToolCallValidationError(str(exc)) from exc
            raise
        message = completion.choices[0].message

        tool_calls = [
            ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments_raw=tc.function.arguments or "",
            )
            for tc in (message.tool_calls or [])
        ]

        return LLMResponse(content=message.content, tool_calls=tool_calls, raw=completion)
