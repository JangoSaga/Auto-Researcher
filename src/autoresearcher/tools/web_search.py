"""Web search tool — DuckDuckGo via `ddgs` (no API key, $0).

This is the agent's window onto information newer than the model's training
cutoff. We format results as a numbered list that includes each SOURCE url, so
the model can cite them in its final answer — the seed of the citation
discipline we make rigorous in Phase 3 (RAG) and enforce in Phase 6 (evals).
"""

from __future__ import annotations

from ddgs import DDGS

from autoresearcher.tools.base import Tool

# Hard cap so the model can't request a huge, slow, token-heavy result set.
_MAX_RESULTS_CEILING = 10


def web_search(query: str, max_results: int = 5) -> str:
    max_results = max(1, min(int(max_results), _MAX_RESULTS_CEILING))
    try:
        # timeout is a reliability guard: a hung search must not hang the agent.
        with DDGS(timeout=15) as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
    except Exception as exc:
        # Returned, not raised: the loop feeds this back so the model can retry
        # with a different query instead of the whole run crashing.
        return f"ERROR: web search failed for {query!r}: {exc}"

    if not results:
        return f"No results found for {query!r}. Try rephrasing the query."

    lines = []
    for i, r in enumerate(results, start=1):
        title = r.get("title", "").strip()
        body = r.get("body", "").strip()
        # ddgs has used both 'href' and 'url' across versions; handle either.
        url = (r.get("href") or r.get("url") or "").strip()
        lines.append(f"[{i}] {title}\n{body}\nSOURCE: {url}")
    return "\n\n".join(lines)


web_search_tool = Tool(
    name="web_search",
    description=(
        "Search the web for current or factual information. Returns a numbered "
        "list of results, each with a title, snippet, and SOURCE url. Use this "
        "for anything you are unsure about or that may have changed recently, "
        "and cite the SOURCE urls in your final answer."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query.",
            },
            "max_results": {
                "type": "integer",
                "description": "How many results to return (1-10, default 5).",
            },
        },
        "required": ["query"],
    },
    func=web_search,
)
