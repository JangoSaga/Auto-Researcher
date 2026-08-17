"""Tool abstraction + registry.

A `Tool` bundles the two faces of a capability:
  1. its SCHEMA (name, description, JSON-Schema parameters) — what the model
     sees and reasons about when deciding to act, and
  2. its IMPLEMENTATION (`func`) — the Python we actually run.

The description and parameter docs are prompt engineering: they are the only
thing the model knows about the tool, so they must clearly say WHEN to use it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # a JSON Schema object describing the arguments
    func: Callable[..., str]

    def to_openai_schema(self) -> dict:
        """Render this tool in the format the chat-completions API expects."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def run(self, arguments: dict) -> str:
        """Execute the tool. Always returns a string (the observation)."""
        return self.func(**arguments)


class ToolRegistry:
    """A named collection of tools the agent is allowed to use.

    Becomes the natural home for tool allow-lists (a Phase 6 guardrail): if a
    tool isn't registered, the agent literally cannot call it.
    """

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs(self) -> list[dict]:
        """All tool schemas, ready to pass as `tools=` to the provider."""
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools
