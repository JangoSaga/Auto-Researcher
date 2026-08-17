"""CLI entrypoint.

    uv run autoresearcher "your question here"      # run the ReAct agent
    uv run autoresearcher                            # no question -> config summary

Flags:
    --provider {groq|ollama|google|mock}   override the configured default
    --max-steps N                          tool-use ceiling (default 8)
    --quiet                                hide the step-by-step trace
"""

from __future__ import annotations

import argparse
import sys

from autoresearcher import __version__
from autoresearcher.agent import ReActAgent
from autoresearcher.config import get_settings
from autoresearcher.llm import get_provider
from autoresearcher.tools import default_tools


def _print_config_summary() -> None:
    settings = get_settings()
    print(f"AutoResearcher v{__version__} — scaffold is alive.")
    print(f"  Default LLM provider : {settings.llm_provider}")
    print(f"  Groq model           : {settings.groq_model}")
    print(f"  Groq key present     : {bool(settings.groq_api_key)}")
    print(f"  Ollama host / model  : {settings.ollama_host} / {settings.ollama_model}")
    print('\nAsk a question, e.g.:  uv run autoresearcher "What day is it today?"')


def main() -> None:
    parser = argparse.ArgumentParser(prog="autoresearcher", description="AutoResearcher CLI")
    parser.add_argument("question", nargs="*", help="the research question")
    parser.add_argument("--provider", default=None, help="override LLM provider")
    parser.add_argument("--max-steps", type=int, default=8, help="tool-use step ceiling")
    parser.add_argument("--quiet", action="store_true", help="hide the step trace")
    args = parser.parse_args()

    question = " ".join(args.question).strip()
    if not question:
        _print_config_summary()
        return

    try:
        provider = get_provider(name=args.provider)
    except ValueError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    agent = ReActAgent(
        provider=provider,
        tools=default_tools(),
        max_steps=args.max_steps,
        verbose=not args.quiet,
    )

    print(f'Question: {question}')
    print(f"Provider: {provider.name}\n")
    if not args.quiet:
        print("Trace:")

    result = agent.run(question)

    print("\n" + "=" * 70)
    print("ANSWER")
    print("=" * 70)
    print(result.answer)
    print(
        f"\n({len(result.steps)} steps, stopped because: {result.stopped_reason})"
    )


if __name__ == "__main__":
    main()
