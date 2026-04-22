# Multi-Agent Coding System — Full Project Specification

## What This Project Is

Build a multi-agent AI coding system where specialized AI agents collaborate to write, review, secure, test, and document code. Think of it as building your own mini version of Cursor/Claude Code from scratch, but with multiple agents that each have a specific job.

The system demonstrates every major system design and AI engineering concept used in production systems: multi-agent orchestration, RAG, MCP-style tool use, event sourcing, CQRS, saga pattern, circuit breakers, caching, idempotency, and more.

## Environment & Available Tooling

- **OS**: macOS (Apple Silicon)
- **Python**: 3.14 (at /opt/homebrew/bin/python3)
- **Package Manager**: UV (installed via Homebrew)
- **Ollama**: v0.14.2 — running locally with these models already pulled:
  - `qwen2.5-coder:7b` (local coding model, FREE)
  - `nomic-embed-text` (local embedding model for RAG, FREE)
- **Docker Desktop**: Installed and running at /Applications/Docker.app
- **Homebrew**: Available
- **Project Directory**: `/Users/swayamdesai/Desktop/multi-agent-coder/`

## Budget Constraint

$20/month total. This means:
- $15/month for Claude Sonnet API (optional, for the orchestrator and coding agent when quality matters)
- $5 buffer
- Everything else must be FREE (Ollama local models, self-hosted infrastructure via Docker)
- The system MUST work fully offline with Ollama only (Claude is an optional upgrade)

## Architecture Overview

```
CLI / FastAPI REST API / WebSocket
        │
   API Gateway Layer (FastAPI middleware: rate limiting, auth, request routing)
        │
   Orchestrator Agent (LangGraph StateGraph)
        │
   ┌────┴────────────────────────────────────┐
   │    Message Bus (RabbitMQ)               │
   ├──────┬──────┬──────┬──────┬─────────────┤
   │Coding│Review│Secur-│Test  │Documentation│
   │Agent │Agent │ity   │Agent │Agent        │
   └──────┴──────┴──────┴──────┴─────────────┘
        │
   Shared Services: RAG Pipeline, Tool Registry, Memory Store
        │
   Infrastructure: PostgreSQL, Qdrant, Redis, RabbitMQ (all in Docker Compose)
```

## Technology Stack

| Component | Technology | Why |
|---|---|---|
| Language | Python 3.14 | Everything runs in Python |
| Package Manager | UV | Fast, modern Python package manager |
| LLM (local, free) | Ollama with qwen2.5-coder:7b | Free local coding model |
| LLM (cloud, $15/mo) | Claude Sonnet via anthropic SDK | Best code quality when budget allows |
| Embeddings | Ollama nomic-embed-text | Free local embeddings |
| Vector Database | Qdrant (Docker) | Production-grade vector search with hybrid search support |
| Primary Database | PostgreSQL 16 (Docker) | Task history, event store, agent execution logs |
| Cache / Session Store | Redis Stack (Docker) | Working memory, rate limiting, pub/sub, caching |
| Message Queue | RabbitMQ (Docker) | Agent task routing, dead letter queues, backpressure |
| Orchestration | LangGraph | Graph-based state machine with checkpointing |
| RAG Framework | Custom (no LlamaIndex) | Code-aware chunking + Qdrant + Ollama embeddings |
| API | FastAPI | Async, WebSocket support, auto OpenAPI docs |
| CLI | Rich + Click | Beautiful terminal UI |
| Observability | structlog + Prometheus metrics endpoint | Structured logging and metrics |
| Infrastructure | Docker Compose | All databases and services in one command |

## Docker Compose Infrastructure

Create a `docker-compose.yml` that runs these services:

1. **PostgreSQL 16** on port 5432
   - Database name: `multiagent`
   - User: `agent` / Password: `agent_password`
   - Volume: `./data/postgres` for persistence
   - Health check: `pg_isready`

2. **Qdrant** (latest) on ports 6333 (HTTP) and 6334 (gRPC)
   - Volume: `./data/qdrant` for persistence
   - Health check: curl the health endpoint

3. **Redis Stack** on port 6379
   - Volume: `./data/redis` for persistence
   - Health check: `redis-cli ping`

4. **RabbitMQ** (management image) on ports 5672 (AMQP) and 15672 (management UI)
   - Default user: `agent` / Password: `agent_password`
   - Volume: `./data/rabbitmq` for persistence
   - Health check: `rabbitmq-diagnostics -q ping`

## Project Directory Structure

```
multi-agent-coder/
├── pyproject.toml                    # UV project config with all dependencies
├── .env                              # Environment variables (created from .env.example)
├── .env.example                      # Template for env vars
├── .gitignore                        # Ignore data/, .env, __pycache__, etc.
├── docker-compose.yml                # PostgreSQL, Qdrant, Redis, RabbitMQ
├── README.md                         # Project overview and setup instructions
│
├── src/
│   ├── __init__.py
│   │
│   ├── core/                         # Shared models, config, LLM abstraction
│   │   ├── __init__.py
│   │   ├── config.py                 # Pydantic Settings (loads from .env)
│   │   ├── models.py                 # All Pydantic models (Task, AgentMessage, etc.)
│   │   ├── llm.py                    # LLMProvider: hybrid Ollama/Claude abstraction
│   │   └── database.py               # PostgreSQL connection + SQLAlchemy models + event store
│   │
│   ├── agents/                       # All agent implementations
│   │   ├── __init__.py
│   │   ├── base.py                   # BaseAgent: core agent loop with tool calling
│   │   ├── coding.py                 # CodingAgent: writes code
│   │   ├── review.py                 # ReviewAgent: reviews code quality
│   │   ├── security.py               # SecurityAgent: scans for vulnerabilities
│   │   ├── testing.py                # TestAgent: generates and runs tests
│   │   └── documentation.py          # DocAgent: generates documentation
│   │
│   ├── orchestrator/                 # LangGraph orchestration
│   │   ├── __init__.py
│   │   ├── graph.py                  # LangGraph StateGraph definition
│   │   ├── state.py                  # Graph state TypedDict
│   │   └── planner.py                # Task decomposition into DAG
│   │
│   ├── rag/                          # RAG pipeline
│   │   ├── __init__.py
│   │   ├── ingestion.py              # Code-aware chunking + Qdrant storage
│   │   └── retriever.py              # Hybrid retrieval from Qdrant
│   │
│   ├── tools/                        # Tools that agents can call (MCP-style)
│   │   ├── __init__.py
│   │   ├── filesystem.py             # read_file, write_file, list_directory, search_files
│   │   ├── terminal.py               # run_command (sandboxed shell execution)
│   │   └── registry.py               # Central tool registry
│   │
│   ├── memory/                       # Three-tier memory system
│   │   ├── __init__.py
│   │   ├── working.py                # Redis-backed short-term memory (per-task)
│   │   ├── episodic.py               # PostgreSQL event store (task history)
│   │   └── semantic.py               # Qdrant-backed long-term learnings
│   │
│   ├── messaging/                    # RabbitMQ message bus
│   │   ├── __init__.py
│   │   ├── publisher.py              # Publish messages to agent queues
│   │   ├── consumer.py               # Consume messages from queues
│   │   └── schemas.py                # Message schemas
│   │
│   └── api/                          # FastAPI application
│       ├── __init__.py
│       ├── main.py                   # FastAPI app with all routes
│       ├── middleware.py              # Rate limiting, circuit breaker, logging middleware
│       └── websocket.py              # WebSocket for real-time agent status streaming
│
├── cli.py                            # Rich CLI for interactive use
│
├── scripts/
│   ├── setup_db.py                   # Initialize PostgreSQL tables
│   ├── setup_qdrant.py               # Create Qdrant collections
│   └── ingest_codebase.py            # Ingest a codebase into RAG
│
├── tests/
│   ├── __init__.py
│   ├── test_llm_provider.py
│   ├── test_coding_agent.py
│   ├── test_rag_pipeline.py
│   ├── test_tools.py
│   └── test_api.py
│
├── workspace/                        # Sandbox directory where agents write code
│   └── .gitkeep
│
└── data/                             # Persistent data (Docker volumes, gitignored)
    └── .gitkeep
```

## Detailed Component Specifications

### 1. Core Config (`src/core/config.py`)

Use `pydantic-settings` to load from `.env`:

Fields:
- `anthropic_api_key: str = ""` — Claude API key (optional)
- `llm_provider: str = "ollama"` — "ollama", "claude", or "hybrid"
- `ollama_base_url: str = "http://localhost:11434"`
- `ollama_coding_model: str = "qwen2.5-coder:7b"`
- `ollama_embed_model: str = "nomic-embed-text"`
- `claude_model: str = "claude-sonnet-4-20250514"`
- `workspace_dir: str = "./workspace"`
- `qdrant_url: str = "http://localhost:6333"`
- `qdrant_collection: str = "codebase"`
- `postgres_url: str = "postgresql+asyncpg://agent:agent_password@localhost:5432/multiagent"`
- `redis_url: str = "redis://localhost:6379"`
- `rabbitmq_url: str = "amqp://agent:agent_password@localhost:5672/"`
- `log_level: str = "INFO"`
- `max_tool_iterations: int = 10`
- `max_agent_retries: int = 3`
- `task_timeout_seconds: int = 300`

Property `is_claude_enabled` returns True if anthropic_api_key is set and provider is "claude" or "hybrid".

### 2. Core Models (`src/core/models.py`)

All Pydantic v2 models:

**Enums:**
- `TaskStatus`: pending, planning, executing, reviewing, completed, failed, blocked
- `AgentType`: orchestrator, coding, review, security, testing, documentation
- `Severity`: blocker, major, minor, nit
- `MessageType`: task, result, feedback, error

**Models:**
- `Task`: task_id (UUID4, auto), title, description, status, created_at (auto), updated_at, parent_task_id, subtasks (list[UUID]), assigned_agent, result (dict|None), error (str|None), retry_count, max_retries=3, metadata (dict)
- `AgentMessage`: message_id (UUID4, auto), task_id, source_agent, target_agent, message_type, payload (dict), timestamp (auto), requires_human_review=False
- `CodeOutput`: language, file_path, code, explanation
- `ReviewComment`: file_path, line_number (int|None), severity, comment, suggestion (str|None)
- `ReviewResult`: approved (bool), comments (list[ReviewComment]), summary
- `SecurityFinding`: finding_type, severity, file_path, line_number, description, recommendation, cvss_score (float|None)
- `SecurityReport`: passed (bool), findings (list[SecurityFinding]), summary
- `ToolCall`: tool_name, arguments (dict)
- `ToolResult`: tool_name, success (bool), output (Any), error (str|None)
- `RAGContext`: chunks (list[str]), sources (list[str]), scores (list[float])
- `LLMResponse`: content (str), tool_calls (list[ToolCall]), model (str), usage (dict), cost_usd (float)
- `TaskEvent`: event_id (UUID4, auto), task_id, event_type (str), agent_type (AgentType|None), data (dict), timestamp (auto) — this is for EVENT SOURCING

### 3. LLM Provider (`src/core/llm.py`)

The most critical abstraction. A hybrid provider that routes to Ollama (free) or Claude (paid):

**Class `LLMProvider`:**
- Constructor takes Settings, initializes Ollama client and optionally Anthropic client
- `async generate(messages, tools=None, model_preference="local") -> LLMResponse`
  - model_preference: "local" (always Ollama), "cloud" (always Claude), "best" (Claude if available, else Ollama)
  - For Ollama: use the `ollama` Python package's `chat()` function with tool support, wrapped in `asyncio.to_thread()`
  - For Claude: use `anthropic.Anthropic().messages.create()` with tool_use, wrapped in `asyncio.to_thread()`
  - Track token usage and compute cost (Sonnet: $3/1M input, $15/1M output)
  - Log every call with structlog: model, token count, latency, cost
- `async embed(texts: list[str]) -> list[list[float]]`
  - Always use Ollama nomic-embed-text (free)
  - Batch texts, embed via `ollama.embed()`
  - Return list of embedding vectors

The tool schema format must work for both providers. Use a common format internally and convert to provider-specific format in each method:
- For Ollama: tools are in OpenAI-compatible format
- For Claude: tools use Anthropic's tool_use format with input_schema

Include a **circuit breaker** on both providers: if 5 calls fail within 60 seconds, the circuit opens for 30 seconds. During open state, immediately return an error. After 30s, allow one test call (half-open). If it succeeds, close the circuit.

### 4. Database Layer (`src/core/database.py`)

PostgreSQL via SQLAlchemy (async) with these tables:

- **tasks**: id (UUID PK), title, description, status, created_at, updated_at, parent_task_id (FK self), assigned_agent, result (JSONB), error, retry_count, metadata (JSONB)
- **task_events**: id (UUID PK), task_id (FK), event_type, agent_type, data (JSONB), timestamp — append-only EVENT SOURCING table
- **agent_executions**: id (UUID PK), task_id (FK), agent_type, started_at, completed_at, model_used, input_tokens, output_tokens, cost_usd, success (bool), output (JSONB), error
- **file_hashes**: file_path (PK), content_hash, last_indexed_at — for RAG incremental indexing (BLOOM FILTER concept)

Provide:
- `async init_db()` — create all tables
- `async save_task(task)`, `async get_task(task_id)`, `async list_tasks()`
- `async append_event(task_id, event_type, agent_type, data)` — event sourcing
- `async get_task_events(task_id)` — replay events
- `async save_execution(...)` — log agent execution
- `async get_file_hash(path)`, `async save_file_hash(path, hash)` — for RAG dedup

### 5. BaseAgent (`src/agents/base.py`)

Abstract base class that implements the core agent loop:

**Constructor**: Takes agent_type, llm_provider, tool_registry, rag_retriever, memory_store, model_preference

**Abstract properties** (subclasses must override):
- `system_prompt: str` — the agent's persona and instructions
- `available_tools: list[str]` — which tools this agent can use

**`async run(task: Task) -> dict`** — the main agent loop:
1. Log "agent_started" event
2. Retrieve RAG context relevant to the task description
3. Build message list: system prompt + RAG context as a "here's relevant existing code" section + task description
4. Call LLM with tool schemas
5. If response contains tool_calls: execute each tool, append results to conversation, loop back to step 4
6. If response is plain text (no tool_calls): parse output, log "agent_completed" event, return result
7. If max iterations reached: log warning, return error
8. Track total cost across all LLM calls

**`_build_messages(task, rag_context) -> list[dict]`**: Format the initial conversation with system prompt and RAG context

**`_append_tool_interaction(messages, response, tool_results) -> list[dict]`**: Add the assistant's tool calls and their results to the conversation in the correct format for the next LLM call

**`_parse_output(content) -> dict`**: Override in subclasses to extract structured data from LLM response

### 6. CodingAgent (`src/agents/coding.py`)

Inherits BaseAgent. model_preference="best" (uses Claude if available, else Ollama).

System prompt instructs it to:
- Understand requirements fully before coding
- Look at RAG context to match existing code style
- Plan approach before writing
- Use write_file tool to create files
- Add docstrings, type hints, error handling
- Provide a structured summary at the end with files created, design decisions, and summary

Available tools: read_file, write_file, list_directory, search_files, run_command

Parse output: extract file paths, design decisions, summary from the markdown response.

### 7. ReviewAgent (`src/agents/review.py`)

Inherits BaseAgent. model_preference="local" (uses Ollama to save money).

System prompt instructs it to:
- Read all files mentioned in the task
- Evaluate: correctness, code style, performance, maintainability, error handling
- Produce BLOCKER/MAJOR/MINOR/NIT severity comments
- Output a structured JSON with: approved (bool), comments (list), summary
- BLOCKER = must fix, MAJOR = should fix, MINOR = nice to fix, NIT = stylistic

Available tools: read_file, list_directory, search_files (read-only, cannot write)

### 8. SecurityAgent (`src/agents/security.py`)

Inherits BaseAgent. model_preference="local".

System prompt instructs it to:
- Read all generated code files
- Check for OWASP Top 10 vulnerabilities: SQL injection, XSS, CSRF, hardcoded secrets, insecure deserialization, etc.
- Check for hardcoded API keys, passwords, tokens
- Check for insecure dependencies or patterns
- Output structured JSON: passed (bool), findings (list with severity + description + recommendation), summary
- BLOCKER if any critical security issue found

Available tools: read_file, list_directory, search_files, run_command (for running security checks)

### 9. TestAgent (`src/agents/testing.py`)

Inherits BaseAgent. model_preference="local".

System prompt instructs it to:
- Read the code that was generated
- Generate comprehensive unit tests (pytest for Python, jest for JS, etc.)
- Test edge cases, boundary conditions, error paths, happy paths
- Use write_file to create test files
- Use run_command to actually run the tests
- Report test results: passed, failed, coverage estimate

Available tools: read_file, write_file, list_directory, run_command

### 10. DocumentationAgent (`src/agents/documentation.py`)

Inherits BaseAgent. model_preference="local".

System prompt instructs it to:
- Read all generated code
- Generate/update README with: what it does, how to install, how to use, API reference
- Add docstrings to any functions missing them
- Generate usage examples

Available tools: read_file, write_file, list_directory

### 11. RAG Ingestion (`src/rag/ingestion.py`)

**Class `CodeIngestionPipeline`:**
- Constructor: takes Settings, LLMProvider, initializes Qdrant client (using `qdrant-client` Python package)
- Creates collection "codebase" with cosine similarity if it doesn't exist
- Vector size: 768 (nomic-embed-text output dimension)

**`async ingest_directory(directory, extensions=None)`:**
- Default extensions: .py, .js, .ts, .jsx, .tsx, .java, .go, .rs, .cpp, .c, .rb, .sh
- Walk directory recursively, skip: .git, node_modules, __pycache__, venv, .venv, dist, build, data
- For each file: check file_hashes table in PostgreSQL — if hash unchanged, skip (BLOOM FILTER / dedup concept)
- If changed: chunk → embed → upsert to Qdrant → update hash in PostgreSQL

**`_chunk_code(code, file_path, chunk_lines=60, overlap=10) -> list[dict]`:**
- Code-aware chunking: try to split on function/class boundaries (detect `def `, `class `, `function `, `func `, `fn `, `public `, `private `)
- If a natural boundary isn't found within chunk_lines, fall back to line-based splitting with overlap
- Each chunk metadata: file_path, start_line, end_line, language, chunk_type (function/class/block)

**`_detect_language(file_path) -> str`:** Map file extension to language name

### 12. RAG Retriever (`src/rag/retriever.py`)

**Class `RAGRetriever`:**
- Constructor: takes Settings, LLMProvider, initializes Qdrant client

**`async retrieve(query, n_results=5, filter_language=None) -> RAGContext`:**
1. Embed the query using LLMProvider.embed()
2. Search Qdrant collection with the embedding vector
3. Optionally filter by language metadata
4. Return RAGContext with chunks (code text), sources (file paths), scores (similarity)

**`async retrieve_for_task(task_description, language=None) -> RAGContext`:**
- Higher-level: prepend "code implementation for: " to improve retrieval
- Call retrieve() with language filter

### 13. Tool Registry (`src/tools/registry.py`)

Central registry where all tools register themselves.

**Class `ToolRegistry`:**
- Constructor: takes workspace_dir, creates FileSystemTools and TerminalTools instances
- `get_schemas(tool_names=None) -> list[dict]`: Return tool JSON schemas (for LLM function calling). If tool_names provided, filter. Format: {name, description, parameters (JSON Schema)}
- `async execute(tool_name, arguments) -> ToolResult`: Route to the correct tool handler, execute, return result. Wrap in try/except for safety.
- `get_tool_names() -> list[str]`: List all registered tool names

### 14. FileSystem Tools (`src/tools/filesystem.py`)

Tools: read_file, write_file, list_directory, search_files

**SECURITY**: All path operations are sandboxed to workspace_dir. Use `Path.resolve()` and check that the resolved path starts with the workspace root. Reject directory traversal attempts (../).

Each tool has a JSON schema definition and an async implementation that returns ToolResult.

### 15. Terminal Tools (`src/tools/terminal.py`)

Tool: run_command

**SECURITY**: Blocked commands list: rm -rf /, sudo, mkfs, dd if=, format, shutdown, reboot. Validate before execution.

Use `asyncio.create_subprocess_shell()` with:
- Working directory set to workspace_dir
- Timeout enforcement (default 30s)
- Capture stdout and stderr
- Return ToolResult with combined output

### 16. Memory System

**Working Memory (`src/memory/working.py`):**
- Redis-backed per-task scratchpad
- `async set(task_id, key, value, ttl=7200)` — store with 2hr TTL
- `async get(task_id, key) -> Any`
- `async get_all(task_id) -> dict` — get all memory for a task
- `async clear(task_id)` — clear task memory
- Keys namespaced as `memory:{task_id}:{key}`

**Episodic Memory (`src/memory/episodic.py`):**
- Thin wrapper around the PostgreSQL task_events table
- `async record_event(task_id, event_type, agent_type, data)` — append event
- `async get_history(task_id) -> list[TaskEvent]` — replay events
- `async get_recent_tasks(limit=10) -> list[Task]` — for learning from past tasks

**Semantic Memory (`src/memory/semantic.py`):**
- Qdrant collection "agent_memory" (separate from codebase)
- `async store_learning(task_summary, outcome, tags)` — embed and store a distilled learning
- `async recall(query, n=3) -> list[str]` — retrieve relevant past learnings
- Used by agents to learn from past successes/failures

### 17. Messaging (`src/messaging/`)

RabbitMQ-based message bus for agent communication.

**Publisher (`publisher.py`):**
- Connect to RabbitMQ using `aio-pika`
- `async publish(queue_name, message: AgentMessage)` — publish to a specific agent queue
- Topic exchange: `agent_exchange`
- Routing keys: `agent.coding`, `agent.review`, `agent.security`, etc.
- Messages are persistent (delivery_mode=2)

**Consumer (`consumer.py`):**
- `async consume(queue_name, callback)` — consume messages from a queue
- Prefetch count = 1 (BACKPRESSURE — agent processes one task at a time)
- Auto-acknowledge after successful processing
- On failure: nack + requeue (up to max_retries), then send to DLQ
- Dead letter exchange: `agent_dlq_exchange`

### 18. Orchestrator (`src/orchestrator/`)

LangGraph-based orchestration that coordinates all agents.

**State (`state.py`):**
```
class OrchestratorState(TypedDict):
    task: Task
    plan: list[dict]              # DAG of subtasks
    current_step: int
    agent_results: dict           # agent_type -> result
    retry_counts: dict            # agent_type -> count
    status: str
    error: Optional[str]
    final_output: Optional[dict]
```

**Graph (`graph.py`):**
LangGraph StateGraph with these nodes:
1. **planner**: Takes the task, uses LLM to decompose into subtasks and determine agent order
2. **coding_node**: Runs CodingAgent
3. **review_node**: Runs ReviewAgent on the coding output
4. **security_node**: Runs SecurityAgent on the coding output
5. **test_node**: Runs TestAgent on the coding output
6. **docs_node**: Runs DocumentationAgent
7. **merger**: Collects all results, decides if task is complete
8. **retry_router**: If review/security fails, routes back to coding with feedback (SAGA PATTERN compensating action)

Edges (conditional):
- planner → coding_node (always)
- coding_node → review_node AND security_node AND test_node (FAN-OUT — parallel)
- review_node, security_node, test_node → merger (FAN-IN — wait for all)
- merger → docs_node (if all passed)
- merger → retry_router (if any failed)
- retry_router → coding_node (if retries remaining)
- retry_router → END (if max retries exceeded — BLOCKED status)
- docs_node → END (COMPLETED)

**Planner (`planner.py`):**
- Uses LLM to analyze the task and create an execution plan
- Determines which agents are needed (not every task needs security + tests)
- Returns a structured plan with agent sequence and dependencies

### 19. API (`src/api/`)

**Main App (`main.py`):**

FastAPI application with these endpoints:

- `GET /health` — liveness check (returns 200 if process is alive)
- `GET /health/ready` — readiness check (verifies Ollama, PostgreSQL, Qdrant, Redis, RabbitMQ are reachable)
- `POST /tasks` — create a new task (accepts title, description, returns Task with UUID)
- `GET /tasks` — list all tasks (with pagination: skip, limit)
- `GET /tasks/{task_id}` — get task by ID with current status and result
- `POST /tasks/{task_id}/run` — execute a task through the full agent pipeline (returns immediately, runs async)
- `GET /tasks/{task_id}/events` — get all events for a task (EVENT SOURCING replay)
- `POST /rag/ingest` — trigger RAG ingestion for a directory
- `GET /metrics` — Prometheus-format metrics (task counts, agent latencies, error rates, costs)
- `WebSocket /ws/tasks/{task_id}` — stream real-time agent status updates

On startup: initialize all components (Settings, DB, LLMProvider, ToolRegistry, RAGRetriever, MemoryStores, MessageBus, Orchestrator). Run `setup_db` and `setup_qdrant` migrations.

**Middleware (`middleware.py`):**
- **Rate Limiting**: Token bucket per IP address (configurable, default 60 req/min). Use Redis to track. Return 429 with Retry-After header when exceeded.
- **Request Logging**: Log every request with structlog (method, path, status, latency)
- **CORS**: Allow all origins for development
- **Idempotency**: Check `Idempotency-Key` header — if task with that key exists, return cached result instead of re-executing

**WebSocket (`websocket.py`):**
- Redis Pub/Sub channel per task_id
- When an agent starts/completes/fails, publish event to the channel
- WebSocket endpoint subscribes and forwards events to the connected client

### 20. CLI (`cli.py`)

Interactive CLI using Rich and Click:

- Beautiful banner on startup with project name
- Show system status: which LLM provider is active, which services are connected
- Interactive prompt loop: "What would you like me to code?"
- When task submitted: show real-time progress with Rich status spinners
- Show which agent is currently working
- Display final output in a Rich Panel
- Show cost breakdown per agent
- Commands: /ingest <dir> (trigger RAG), /tasks (list), /status (system health), /quit

### 21. Setup Scripts

**`scripts/setup_db.py`:** Create all PostgreSQL tables. Idempotent (IF NOT EXISTS).
**`scripts/setup_qdrant.py`:** Create Qdrant collections (codebase, agent_memory) with correct vector dimensions (768 for nomic-embed-text). Idempotent.
**`scripts/ingest_codebase.py`:** CLI script to ingest a codebase directory into RAG. Takes directory path as argument.

## System Design Patterns Implemented

Make sure the code clearly implements and comments these patterns:

1. **CQRS**: POST /tasks/run goes through RabbitMQ (write path). GET /tasks reads directly from PostgreSQL (read path).
2. **Event Sourcing**: Every state change appends to task_events. Task current state can be rebuilt by replaying events.
3. **Saga Pattern**: Orchestrator manages multi-agent transaction. If review fails, compensating action is to re-run coding agent with feedback. If max retries exceeded, task is marked BLOCKED.
4. **Circuit Breaker**: On LLMProvider — tracks failures, opens circuit after 5 failures in 60s, half-opens after 30s cooldown.
5. **Backpressure**: RabbitMQ prefetch=1 per agent consumer. API returns 503 if queue depth too high.
6. **Dead Letter Queue**: Failed messages after max retries go to DLQ for later inspection.
7. **Idempotency**: Tasks checked by idempotency key before execution. Duplicate requests return cached result.
8. **Fan-Out / Fan-In**: Review + Security + Test agents run in parallel after coding, merger waits for all.
9. **Rate Limiting**: Token bucket on API endpoints, implemented in Redis.
10. **Health Checks**: Liveness (is process alive) and readiness (are dependencies healthy) endpoints.
11. **Bulkhead**: Each agent type is isolated — one agent's failure doesn't cascade to others.
12. **Caching**: Redis cache-aside for RAG query results (TTL 1 hour). Cache key = hash of query + filters.
13. **Write-Ahead Log**: Before agent executes, write planned action to task_events. On crash recovery, check for incomplete events.

## Dependencies (for pyproject.toml)

```
anthropic
ollama
qdrant-client
chromadb (remove this if using Qdrant only)
fastapi[standard]
uvicorn[standard]
pydantic>=2.0
pydantic-settings
langgraph
langchain-core
sqlalchemy[asyncio]
asyncpg
aio-pika
redis[hiredis]
httpx
structlog
rich
click
prometheus-client
python-dotenv
pytest
pytest-asyncio
```

## How to Run (What the README should say)

```bash
# 1. Start infrastructure
docker compose up -d

# 2. Install dependencies
uv sync

# 3. Copy environment config
cp .env.example .env
# Edit .env to add ANTHROPIC_API_KEY if you have one (optional)

# 4. Initialize database and vector collections
uv run python scripts/setup_db.py
uv run python scripts/setup_qdrant.py

# 5. (Optional) Ingest a codebase for RAG context
uv run python scripts/ingest_codebase.py /path/to/your/project

# 6. Start the API server
uv run uvicorn src.api.main:app --reload --port 8000

# 7. Or use the CLI
uv run python cli.py
```

## Important Implementation Notes

1. ALL code must be complete and runnable. No placeholders, no "# TODO", no "pass". Every function must be fully implemented.
2. Use `structlog` for ALL logging. Configure it to output JSON in production, pretty-print in development.
3. Use type hints everywhere. Use Pydantic models for all data structures.
4. Use `async/await` throughout. The Ollama library is sync, so wrap calls in `asyncio.to_thread()`.
5. Every agent's system prompt should be detailed and well-crafted — the prompt IS the agent's intelligence.
6. Error handling everywhere. Agents should never crash — they should catch exceptions and return error results.
7. The workspace directory is the sandbox. ALL agent file operations are restricted to this directory.
8. Git init the workspace directory on first use so agents can track their changes.
