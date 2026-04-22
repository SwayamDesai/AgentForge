# AgentForge

A multi-agent code generation system where five specialized agents collaborate to write, review, secure, test, and document code. Built on LangGraph with hybrid local/cloud model routing, MCP-based tool integrations, and a production-grade infrastructure layer.

Benchmarked on HumanEval — achieves ~20% improvement over a single-model baseline on complex algorithmic tasks through a parallel review pipeline and fault-tolerant retry loop.

---

## Architecture

```
REST API / WebSocket / CLI
          │
    Orchestrator (LangGraph StateGraph)
          │
    ┌─────▼──────────────────────────────────┐
    │  planning → coding → parallel review   │
    │               ↓                        │
    │     review · security · testing        │
    │               ↓                        │
    │       docs → finalize                  │
    │  (saga retry loop on blockers)         │
    └────────────────────────────────────────┘
          │
    MCP Servers: filesystem · GitHub · Playwright
          │
    RAG (Qdrant) · Episodic Memory · Semantic Cache
          │
    PostgreSQL (event sourcing) · Redis · Celery
```

**Model routing (hybrid):**
- Coding agent → local Ollama (free, `qwen2.5-coder:14b`)
- Review / Security / Testing / Docs → Claude Haiku API (~$0.001/task)

---

## Key Features

- **Parallel multi-agent review** — review, security scan, and test execution run concurrently after coding
- **Saga retry loop** — reviewer feedback is fed back to the coding agent for targeted fixes
- **Circuit breaker** — per-provider failure tracking with automatic fallback between Ollama and Claude
- **Semantic + prompt caching** — Qdrant-backed response cache and Anthropic prompt caching to reduce redundant LLM calls
- **Episodic memory** — vector store of past task outcomes; similar experiences are retrieved and injected as context at runtime
- **Event sourcing** — every agent action is recorded as an immutable event in PostgreSQL; full task replay supported
- **MCP integrations** — sandboxed filesystem tools, GitHub repo creation and push, Playwright browser automation for UI testing
- **Celery task queue** — async execution with Redis broker; tasks survive server restarts

---

## Prerequisites

- **Docker Desktop** running
- **Ollama** with models pulled:
  ```bash
  ollama pull qwen2.5-coder:14b
  ollama pull nomic-embed-text
  ```
- **UV** (`brew install uv`)
- Optional: Anthropic API key for hybrid mode

---

## Quick Start

```bash
# 1. Start infrastructure
docker compose up -d

# 2. Install dependencies
uv sync

# 3. Configure environment
cp .env.example .env
# Set ANTHROPIC_API_KEY and LLM_PROVIDER=hybrid for best results

# 4. Initialise database and vector store
uv run python scripts/setup_db.py
uv run python scripts/setup_qdrant.py

# 5. Start the API
uv run uvicorn src.api.main:app --reload --port 8000

# Or use the CLI
uv run python cli.py
```

---

## Benchmark

```bash
# Run HumanEval — multi-agent vs single-model baseline
uv run python benchmarks/run.py --mode both --direct --n 20 --offset 80
```

Results are saved to `benchmarks/results/`. The multi-agent pipeline consistently outperforms the single-model baseline on harder problems where the review-and-retry loop catches logical errors and edge cases.

---

## UI Testing Demo

```bash
uv run python run_ui_task.py
```

Builds a Todo web app, navigates to it in a headless browser, and takes a screenshot — fully automated via the Playwright MCP integration.

---

## REST API

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Liveness check |
| POST | `/tasks/run` | Submit and execute a task |
| GET | `/tasks/{id}` | Get task status and result |
| GET | `/tasks/{id}/events` | Replay full event log |
| WS | `/ws/tasks/{id}` | Real-time progress stream |
| GET | `/metrics` | Prometheus metrics |

Interactive docs: `http://localhost:8000/docs`

---

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `hybrid` | `ollama`, `claude`, or `hybrid` |
| `ANTHROPIC_API_KEY` | — | Claude API key |
| `OLLAMA_CODING_MODEL` | `qwen2.5-coder:14b` | Local coding model |
| `CLAUDE_MODEL` | `claude-haiku-4-5-20251001` | Cloud review model |
| `WORKSPACE_DIR` | `./workspace` | Agent file output directory |
| `QDRANT_URL` | `http://localhost:6333` | Vector store |
| `POSTGRES_URL` | `postgresql+asyncpg://...` | Event store |
| `REDIS_URL` | `redis://localhost:6379` | Cache and task broker |
| `PLAYWRIGHT_ENABLED` | `true` | Enable browser automation |

---

## Stack

Python · LangGraph · FastAPI · Ollama · Anthropic · Qdrant · PostgreSQL · Redis · Celery · Playwright · MCP
