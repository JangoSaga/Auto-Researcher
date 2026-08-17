# AutoResearcher

A production-grade, multi-agent **autonomous research system**. Give it a research
question; it plans a strategy, autonomously calls tools (web search, retrieval,
code execution), coordinates specialist sub-agents, self-critiques its output, and
returns a **structured, cited report**.

Built phase-by-phase as a hands-on agentic-AI engineering course. Each phase teaches
one concept and ships real, working code.

---

## One-Page Spec

### Inputs
- A natural-language **research question** (single or multi-part).
- Optional: a **private document set** to ground answers in (Phase 3+).
- Optional: a **session id** to resume and build on prior research (Phase 2+).

### Outputs
- A **structured report**: summary, findings organized by sub-question, and a
  reference list.
- **Inline citations** tracing every non-trivial claim to a source (web URL or
  internal doc chunk).
- **Run metadata**: tools called, tokens used, latency, cost, and any
  provider-fallback events (Phase 7+).

### Success criteria
1. **Grounded** — claims are supported by cited sources; no unsupported assertions
   survive the Critic pass (Phase 5) or the eval harness (Phase 6).
2. **Autonomous** — decomposes a broad question and executes sub-investigations
   without step-by-step human prompting.
3. **Reliable** — keeps running when a free-tier provider throttles, via retries
   and a real fallback chain (Phase 7).
4. **Reproducible & observable** — every run is traced; the eval suite gives a
   pass/fail + quality score (Phases 6–7).
5. **Deployable** — reachable at a live URL that accepts a question and returns a
   report (Phase 8).

### Non-goals (explicitly out of scope)
- Not a general chatbot or coding assistant — research reports only.
- Not real-time / streaming-first; runs are batch, async jobs (seconds to minutes).
- No paid model tiers. Everything runs on free tiers (Groq, Google AI Studio) or
  locally (Ollama). $0 API budget is a hard constraint.
- No authoritative advice in regulated domains (medical/legal/financial); output is
  informational research, not professional counsel.
- Not multi-tenant SaaS; single-user / small-scale deployment.

---

## Tech Stack

| Concern            | Choice                                                        |
|--------------------|---------------------------------------------------------------|
| Language           | Python 3.12                                                   |
| Dependency mgmt    | uv (lockfile-backed, reproducible)                           |
| Primary model      | Groq free tier — `openai/gpt-oss-120b` (tool-calling; catalog rotates) |
| Fallback models    | Ollama (local, offline) · Google AI Studio Gemini Flash      |
| Model abstraction  | Thin provider interface — switch via one env var (Phase 1)   |
| Web search         | DuckDuckGo via `ddgs` (no API key)                           |
| Vector store       | Chroma or Qdrant (decided in Phase 3)                        |
| Orchestration      | Hand-rolled loop (Phase 1) → LangGraph (Phase 5+)            |
| Backend            | FastAPI + async job queue (Phase 8)                         |
| Frontend           | Streamlit or React (decided in Phase 8)                      |
| Evals              | Golden dataset + LLM-as-judge + rule checks (Phase 6)       |
| Observability      | Langfuse or LangSmith (decided in Phase 7)                  |
| CI / packaging     | Docker + GitHub Actions (Phase 8)                           |

---

## Architecture Sketch

```
                         ┌─────────────────────────────┐
   research question ───▶│         SUPERVISOR          │   (Phase 5)
                         │  plan · dispatch · assemble  │
                         └───────────┬─────────────────┘
                                     │
             ┌───────────────────────┼───────────────────────┐
             ▼                       ▼                       ▼
      ┌────────────┐          ┌────────────┐          ┌────────────┐
      │  PLANNER   │          │ RESEARCHER │  (xN,     │   WRITER   │
      │ decompose  │          │  ReAct +   │  parallel)│  drafts    │
      │ into 4–6   │          │  tools     │          │  cited     │
      │ subqs (P4) │          │  (P1)      │          │  report    │
      └────────────┘          └─────┬──────┘          └─────┬──────┘
                                     │                       │
                                     ▼                       ▼
                              ┌────────────┐          ┌────────────┐
                              │   TOOLS    │          │   CRITIC   │
                              │ web search │          │ verify &   │
                              │ retrieval  │          │ send back  │
                              │ calculator │          │ for revise │
                              │ date, etc. │          │  (P5/P6)   │
                              └─────┬──────┘          └────────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    ▼                                ▼
             ┌────────────┐                   ┌────────────┐
             │  MEMORY    │                   │  RAG STORE │
             │ short+long │  (P2)             │ chunks +   │  (P3)
             │  term      │                   │ embeddings │
             └────────────┘                   └────────────┘

   Cross-cutting (Phases 6–7): guardrails · eval harness · tracing ·
   token/cost accounting · retries + provider fallback chain · caching
```

Everything to the right of the question is built incrementally. Phase 1 delivers a
single Researcher (one ReAct loop + tools); each later phase promotes the diagram
one level toward the full multi-agent system.

---

## Repository Layout

```
Auto Researcher/
├── pyproject.toml          # uv-managed deps + tooling config
├── .python-version         # pins Python 3.12 for uv
├── .env.example            # documented settings (copy to .env)
├── .gitignore              # keeps secrets & data artifacts out of git
├── README.md               # this file — one-page spec + architecture
├── docs/
│   └── architecture.md     # fuller design notes, grows each phase
├── src/autoresearcher/
│   ├── __init__.py
│   ├── config.py           # typed settings, .env loading
│   ├── cli.py              # entrypoint: runs the ReAct agent
│   ├── llm/                # provider-agnostic model layer (Phase 1)
│   │   ├── base.py         #   LLMProvider interface + normalized types
│   │   ├── openai_compat.py#   shared impl for OpenAI-compatible endpoints
│   │   ├── groq_provider.py, ollama_provider.py, google_provider.py
│   │   ├── mock_provider.py#   scripted, for deterministic tests
│   │   └── factory.py      #   get_provider() — the one-line switch
│   ├── tools/              # the agent's hands (Phase 1)
│   │   ├── base.py         #   Tool + ToolRegistry + JSON schema
│   │   └── web_search.py, calculator.py, datetime_tool.py
│   └── agent/
│       └── react.py        # the hand-rolled ReAct loop (Phase 1)
└── tests/
    ├── test_smoke.py       # scaffold tripwires
    ├── test_tools.py       # deterministic tool logic
    └── test_agent.py       # ReAct loop via the mock provider
```

New modules (`memory/`, `rag/`, `agents/`, `evals/`, `api/`) are added by the
phase that introduces them, so the tree mirrors the course.

## Try it

```bash
uv run autoresearcher "What day is it today, and what is 2^20?"
uv run autoresearcher "Who founded SpaceX and in what year? How old is the company today?"
uv run autoresearcher --provider ollama "Summarize what an LLM is."   # local fallback
uv run autoresearcher --quiet "..."     # hide the step-by-step trace
```

## Troubleshooting

- **`model ... does not exist`** — Groq rotates its catalog. List models your key
  can access, then set `GROQ_MODEL` in `.env`:
  ```bash
  uv run python -c "import os;from openai import OpenAI;c=OpenAI(base_url='https://api.groq.com/openai/v1',api_key=os.environ['GROQ_API_KEY']);[print(m.id) for m in c.models.list().data]"
  ```
- **Ollama tool calls are unreliable** — tiny models (1–2B) call tools poorly.
  Pull a tool-capable model for the fallback path: `ollama pull qwen2.5:7b`, then
  set `OLLAMA_MODEL=qwen2.5:7b`.

---

## Quickstart

```bash
# 1. Install dependencies into a reproducible virtualenv (uv creates .venv)
uv sync

# 2. Configure secrets
cp .env.example .env        # then paste your free GROQ_API_KEY

# 3. Verify the scaffold
uv run autoresearcher       # prints config summary
uv run pytest               # smoke tests should pass
```

## Development

```bash
uv run ruff check .         # lint
uv run ruff format .        # format
uv run pytest               # tests
```

---

## Course Progress

- [x] **Phase 0** — Project setup & problem framing
- [x] **Phase 1** — Single tool-using agent (ReAct loop)
- [ ] **Phase 2** — Memory & state management
- [ ] **Phase 3** — Retrieval-augmented generation (RAG)
- [ ] **Phase 4** — Planning & task decomposition
- [ ] **Phase 5** — Multi-agent orchestration
- [ ] **Phase 6** — Guardrails, safety & evaluation
- [ ] **Phase 7** — Observability, reliability & cost control
- [ ] **Phase 8** — Production deployment
- [ ] **Phase 9** — Human-in-the-loop & continuous improvement (stretch)
