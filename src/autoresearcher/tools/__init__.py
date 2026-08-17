"""Tool layer: the agent's hands.

`default_tools()` is the standard Phase 1 kit (web search, calculator, date).
Later phases register more (retrieval in Phase 3, etc.) into the same registry.
"""

from autoresearcher.tools.base import Tool, ToolRegistry
from autoresearcher.tools.calculator import calculator_tool
from autoresearcher.tools.datetime_tool import datetime_tool
from autoresearcher.tools.web_search import web_search_tool


def default_tools() -> ToolRegistry:
    return ToolRegistry([web_search_tool, calculator_tool, datetime_tool])


__all__ = ["Tool", "ToolRegistry", "default_tools"]
