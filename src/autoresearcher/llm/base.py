
"""Provider-agnostic LLM interface.

The entire agent talks to `LLMProvider`, never to a vendor SDK. This is the
single most important abstraction in the project: it means swapping Groq for
Ollama for Google is a factory decision, not a rewrite, and it's what lets the
Phase 7 fallback chain keep the system alive when a free tier throttles.

Any backend that can (a) accept chat messages, (b) be told which tools exist,
and (c) return either text OR structured tool calls can implement this contract.
We normalize every provider's response into `LLMResponse` so the loop code above
is identical regardless of who answered.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


class ToolCallValidationError(Exception):
    """Raised when a provider rejects the MODEL's own malformed tool call.

    Some backends (Groq included) validate tool-call arguments server-side and
    return an HTTP 400 instead of handing the bad call back to us. That happens
    inside chat(), before our dispatch logic can see it, so providers translate
    it into this typed error. The agent loop catches it and feeds a correction
    back to the model — turning a hard crash into a recoverable step.
    """


@dataclass
class ToolCall:
    """A single structured tool invocation requested by the model.

    `arguments_raw` is the model's literal JSON string. We keep it raw (not just
    the parsed dict) for two reasons: we can detect malformed JSON explicitly,
    and we can echo it back verbatim when reconstructing the assistant turn so
    the follow-up tool result lines up by id.
    """

    id: str
    name: str
    arguments_raw: str

    @property
    def arguments(self) -> dict:
        """Parsed arguments, or {} if the model emitted malformed JSON."""
        if not self.arguments_raw:
            return {}
        try:
            return json.loads(self.arguments_raw)
        except json.JSONDecodeError:
            return {}

    @property
    def arguments_valid(self) -> bool:
        try:
            json.loads(self.arguments_raw or "{}")
            return True
        except json.JSONDecodeError:
            return False


@dataclass
class LLMResponse:
    """Normalized model reply.

    Either `content` (a final text answer) or `tool_calls` (the model wants to
    act) will be populated. `raw` keeps the untouched provider payload for
    observability/debugging in later phases.
    """

    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: object | None = None

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0


class LLMProvider(ABC):
    """The one interface the agent depends on."""

    name: str = "base"

    @abstractmethod
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Send a conversation (+ optional tool schemas) and return a normalized reply.

        `messages` and `tools` are in OpenAI chat-completions format, which we
        treat as the project's lingua franca because all three real providers
        speak it. A provider that didn't (e.g. a raw text-ReAct model) would
        adapt inside its own `chat()` and still return an `LLMResponse`.
        """
        raise NotImplementedError
