# AgentForge

AgentForge is a repository-level coding agent that inspects a codebase, defines acceptance criteria, creates a minimal patch, verifies it with deterministic tools, and returns an auditable result.

> **Status:** The repository contains a working trust-focused prototype. Its core coding lifecycle, scoped four-layer memory, PostgreSQL graph checkpoints, recoverable execution control, and focused Python evaluation harness are implemented and tested. Authentication remains future work.

## Execution model

The rebuild uses a hierarchical supervisor-worker state machine:

```text
plan -> spec (failing test) -> localize -> code -> observed diff -> static checks
     -> review (advisory) -> container test -> risk gate -> complete
                    ^                              |
                    +-------- bounded repair ------+
```

A run begins by expressing the request as one acceptance test that must be
observed failing before any implementation, and the same test must be observed
passing after it. The authored test's digest is checked at verification time, so
deleting or weakening it blocks the run. `completed` therefore means the
requested behavior is verified, not that no gate objected. An underspecified task is
returned instead of guessed at. Deterministic checks then run before any model
review, so a change that does not compile is repaired without spending a review
or security call. Code review is advisory: its findings are recorded as
unresolved risks rather than vetoing deterministic evidence, while a blocking
security finding still stops the run. A repair loop
that reproduces an earlier failure against an identical artifact set is blocked
instead of consuming its remaining attempts, and every run enforces its declared
wall-clock, model-call, and tool-call budgets at each node boundary.

One supervisor owns state, routing, budgets, approvals, and termination. Specialized workers receive bounded tasks. A run can be marked `completed` only when every required acceptance criterion has deterministic evidence.

Design documents:

- [Product specification](docs/PRODUCT_SPEC.md)
- [Target architecture](docs/ARCHITECTURE.md)
- [Authoritative state model](docs/STATE_MODEL.md)
- [Evaluation contract](docs/EVALUATION.md)
- [Rebuild roadmap](docs/ROADMAP.md)
- [ADR 0001: supervisor-worker state machine](docs/adr/0001-supervisor-state-machine.md)

## Implemented capabilities

The current implementation includes:

- a LangGraph workflow with typed planning, a specification gate that authors and observes a failing acceptance test, deterministic candidate-file localization, coding, observed artifact manifests, containerized syntax/lint checks, advisory review with fail-closed blocking security findings, deterministic container testing, and bounded repair with stall detection;
- three independent inference pools (two Groq organizations and NVIDIA NIM) with per-pool token-bucket pacing over tokens-per-minute and requests-per-minute, per-pool circuit breakers, immediate pool switching on rate limits, and repair escalation to the strongest pool;
- enforced per-run budgets for wall clock, model calls, and tool calls, checked at every node boundary and reported as a blocked run rather than an internal failure;
- structural risk tiering by sensitive path tokens, deletions, and change size, with a signed one-use human approval required before a risky change completes and an opt-in review skip for trivial ones;
- repair attempts that continue the implementer's bounded conversation instead of restarting it, so a retry reacts to the new failure rather than rediscovering the repository;
- reuse of a previously verified test command for the same repository revision, re-validated against command policy because recalled memory is advisory;
- immutable task/repository/revision identity and Pydantic-validated terminal decisions;
- role-based Groq/local model routing with bounded retries, provider fallback, per-task token reservations, request batching, and cache/token-savings metrics;
- exact inference caching for scoped read-only summaries/classifications plus repository/revision-scoped semantic caching; coding, planning, review, security, tool calls, and lifecycle results are never cached;
- allowlisted repository discovery and exact-commit detached Git worktrees;
- a dedicated filesystem MCP process rooted at each task worktree, wrapped by typed runtime capability governance;
- least-privilege implementer/read/verifier tool profiles, protected-path and secret controls, command allowlisting, budgets, idempotency, safe read retries, and persisted tool observations;
- signed, expiring, task/action-bound, one-use human approvals for destructive filesystem operations, narrow GitHub writes, and browser mutations, exposed through a token-free API and local UI;
- structured command evidence including exit code, stderr, duration, and timeout state;
- FastAPI, SSE, WebSocket, CLI, and basic web interfaces;
- PostgreSQL task/event persistence;
- deterministic repository maps and exact repository/commit-scoped Qdrant retrieval;
- batched embeddings/vector writes, content-addressed embedding reuse, and scoped retrieval caching;
- Tree-sitter symbol chunking, dense+BM25 hybrid retrieval, RRF fusion, transparent code-aware reranking, and pinned retrieval evaluations;
- exact repository/revision-scoped working, episodic, semantic, and procedural memory with verified-only durable writes;
- Redis caching and event streaming;
- optional Celery task dispatch;
- a PostgreSQL execution queue/lease with heartbeats, cancellation, checkpointed resume, and startup recovery of queued or stale work;
- a local observability dashboard and telemetry API for state, stage, progress/ETA, latency, model/token usage, cache savings, tool outcomes, rate limiting, fallbacks, repairs, approvals, and failures;
- a paired, governed ten-task Python repository evaluator comparing the full
  lifecycle to one coding agent while separately recording lifecycle,
  independently verified artifact and end-to-end success, plus repair, tokens,
  latency, tool behavior, provider fallback, and rate-limit outcomes.

Capabilities remain in the architecture only when integration tests, safety
requirements, or evaluations justify them.

## Development setup

Requirements:

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- Docker Desktop
- A Groq API key for the recommended free-tier model route
- Ollama only when using local inference or local embeddings

```bash
cp .env.example .env
docker compose up -d
docker compose --profile build-only build executor-image
uv sync --locked
uv run python scripts/setup_db.py
uv run python scripts/setup_qdrant.py
uv run pytest
```

Set `GROQ_API_KEY` in `.env`, then place or clone repositories beneath
`./repositories`. AgentForge never discovers repositories outside the configured
`REPOSITORY_ROOTS` allowlist.

Run the intentionally small paired repository evaluation with:

```bash
uv run python scripts/evaluate_agents.py
```

This requires the configured model provider and the local Docker executor image.
The ten-task default is a realistic regression suite, not a broad performance claim.

Start the API:

```bash
uv run uvicorn src.api.main:app --reload --port 8000
```

Keep the prototype bound to loopback. The API rejects non-loopback clients and
uses a localhost CORS allowlist; do not expose it through a proxy or public
interface without authentication and a separately hardened worker boundary.

Agent commands execute in a new disposable Docker container with network access
disabled, a read-only root filesystem, dropped Linux capabilities, no inherited
host environment, and explicit CPU, memory, PID, output, concurrency, and wall
time limits. A cross-process file-lock bulkhead enforces the local concurrency
budget, while independent in-container deadlines and stale-container reaping
cover abrupt worker failure. Only the exact task worktree is mounted read/write. The fixed image
must be built locally before running tasks; missing Docker or a missing image
fails closed and never falls back to host execution.

Or start the interactive CLI:

```bash
uv run python cli.py
```

## Current API surface

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Process liveness |
| `GET` | `/health/ready` | Dependency readiness |
| `GET` | `/repositories` | List valid repositories under configured roots |
| `POST` | `/tasks` | Create a task |
| `POST` | `/tasks/run` | Create and start a task |
| `POST` | `/tasks/{id}/run` | Start an existing task |
| `GET` | `/tasks/{id}` | Read task state and result |
| `GET` | `/tasks/{id}/events` | Read recorded lifecycle events |
| `GET` | `/tasks/{id}/telemetry` | Read task-level execution, model, cache, tool, and failure telemetry |
| `POST` | `/tasks/{id}/cancel` | Request cooperative cancellation or revoke queued work |
| `POST` | `/tasks/{id}/resume` | Resume an interrupted graph from an unfinished durable checkpoint |
| `GET` | `/tasks/{id}/approvals` | List token-free task-scoped approval requests |
| `GET` | `/tasks/{id}/stream` | Stream task events with SSE |
| `WS` | `/ws/tasks/{id}` | Stream task events with WebSocket |
| `POST` | `/rag/ingest` | Index a configured repository at its exact current commit |
| `GET` | `/metrics` | Prometheus-format process metrics |

## Evaluation policy

No performance improvement is claimed until the rebuilt system is compared with single-shot and single-agent baselines on the same pinned tasks, repository revisions, models, budgets, and execution policies. Provider failures and missing artifacts remain in the denominator.

## Repository layout

```text
src/agents/          prototype worker roles
src/orchestrator/    LangGraph workflow
src/core/            configuration, models, database, model gateway
src/mcp/             MCP client and tool servers
src/rag/             versioned chunking, atomic indexing, and scoped retrieval
src/repository/      repository discovery, worktrees, and deterministic intelligence
src/memory/          typed, scoped four-layer agent memory
src/api/             REST, SSE, WebSocket, and web UI
src/worker/          optional Celery execution
benchmarks/          experimental benchmark harness
tests/               current unit/API tests
docs/                authoritative rebuild specification and decisions
```

## Guiding rule

AgentForge optimizes for verified engineering outcomes—not agent count, model-call count, or infrastructure complexity.
