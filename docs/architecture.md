# Architecture Notes

Living design document. Each phase appends the decisions and module boundaries it
introduced, so this file becomes an audit trail of *why* the system looks the way
it does — the kind of reasoning worth being able to walk an interviewer through.

---

## Design principles

1. **Provider-agnostic model access.** Every LLM call goes through a thin interface,
   never a vendor SDK directly. Swapping Groq → Ollama → Google is one env var. This
   is both a $0-budget survival tactic (free tiers throttle) and standard production
   practice (avoid vendor lock-in, enable fallback chains).

2. **Boundaries mirror the course.** `llm/`, `tools/`, `memory/`, `rag/`, `agents/`,
   `evals/`, `api/` are separate packages introduced by the phase that needs them.
   No premature abstraction; no god-modules.

3. **Config is typed and centralized.** One `Settings` object (pydantic-settings) is
   the single source of truth. Secrets live in `.env`, never in code or git.

4. **Everything testable is tested.** Non-deterministic agent behavior is hard to
   unit-test, so we isolate deterministic seams (tool schemas, parsers, config,
   memory I/O) and cover them, reserving LLM-in-the-loop checks for the eval harness
   (Phase 6).

5. **Observable by construction.** From Phase 7, every run emits traces, token/cost
   counts, latency, and fallback events. You cannot improve what you cannot measure.

---

## Phase 0 — Setup & framing

**Delivered**
- uv project (`pyproject.toml`, `.python-version` → 3.12) with a reproducible env.
- `src/` package layout so import correctness is enforced by install, not cwd luck.
- `config.py`: typed `Settings` + `.env` loading; provider selectable via
  `LLM_PROVIDER`.
- `.gitignore` that blocks secrets (`.env`) and future data artifacts (vector
  indexes, memory stores, response caches).
- `README.md` one-page spec: inputs, outputs, success criteria, non-goals.
- Smoke tests as CI tripwires.

**Key decisions**
- **Python 3.12** (not 3.14): broadest wheel coverage for the LangGraph / Chroma /
  embedding stack added later; avoids "no wheel for this version" blockers mid-course.
- **uv**: fast, lockfile-backed, single tool for env + deps.
- **DuckDuckGo search** (`ddgs`): zero API key, truly $0, adequate for a learning
  project; swappable behind the tool interface if quality becomes limiting.
- **Groq primary + Ollama/Google fallback**: reliable tool-calling on a free tier,
  with a local escape hatch for heavy test runs.

**Open decisions (deferred to the phase that forces them)**
- Chroma vs Qdrant → Phase 3.
- Streamlit vs React → Phase 8.
- Langfuse vs LangSmith → Phase 7.
- Deployment target → Phase 8.

---

<!-- Phase 1+ notes appended here as the course progresses. -->
