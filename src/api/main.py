"""FastAPI application — REST API + WebSocket for the multi-agent coder.

Patterns implemented
--------------------
CQRS          — POST /tasks/{id}/run triggers async orchestrator (write path);
                GET /tasks reads directly from PostgreSQL (read path)
Event Sourcing — GET /tasks/{id}/events replays the append-only event log
Health checks  — /health (liveness) and /health/ready (readiness)
Rate limiting  — Redis token-bucket per IP (RateLimitMiddleware)
Idempotency    — Idempotency-Key header returns cached response (IdempotencyMiddleware)
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator
from uuid import UUID

import structlog
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.core.config import Settings
from src.core.database import Database
from src.core.llm import LLMProvider
from src.core.models import Task, TaskStatus
from src.tools.registry import ToolRegistry
from src.mcp.client import MCPClientManager
from src.rag.retriever import RAGRetriever
from src.rag.ingestion import CodeIngestionPipeline
from src.orchestrator.graph import Orchestrator
from src.observability.tracing import LangfuseTracer
from src.cache.semantic import SemanticTaskCache
from src.memory.episodic import SemanticEpisodicMemory
from src.api.middleware import RateLimitMiddleware, RequestLoggingMiddleware, IdempotencyMiddleware
from src.api.websocket import websocket_task_handler, publish_event, task_channel

logger = structlog.get_logger(__name__)

# ── Pydantic request/response models ─────────────────────────────────────────

class CreateTaskRequest(BaseModel):
    title: str
    description: str
    metadata: dict[str, Any] = {}


class IngestRequest(BaseModel):
    directory: str
    extensions: list[str] | None = None


# ── Application state ─────────────────────────────────────────────────────────

_state: dict[str, Any] = {}


# ── Middleware must be added BEFORE app starts — read settings at module level.
# We call Settings() here so .env values (especially redis_url) are available.
# This is safe because Settings only reads env vars and the .env file; it makes
# no network calls.
_startup_settings = Settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise all shared resources on startup; clean up on shutdown."""
    logger.info("server_startup")

    settings = _startup_settings

    # Ensure workspace directory exists before agents try to write into it
    settings.workspace_dir.mkdir(parents=True, exist_ok=True)

    db = Database(settings)
    await db.init_db()

    tracer = LangfuseTracer(settings)
    llm = LLMProvider(settings, tracer=tracer)

    # Start MCP client manager (filesystem + optional GitHub/Playwright servers)
    mcp = MCPClientManager(settings)
    await mcp.start()

    # Keep ToolRegistry as fallback if MCP fails to start any tools
    fallback_tools = ToolRegistry(str(settings.workspace_dir))
    tools = mcp if mcp.get_tool_names() else fallback_tools

    rag = RAGRetriever(settings, llm)
    ingestion = CodeIngestionPipeline(settings, llm, db)

    episodic_memory: SemanticEpisodicMemory | None = None
    if settings.episodic_memory_enabled:
        try:
            episodic_memory = SemanticEpisodicMemory(settings.qdrant_url, llm)
            logger.info("episodic_memory_enabled")
        except Exception as exc:
            logger.warning("episodic_memory_unavailable", error=str(exc))

    orchestrator = Orchestrator(settings, llm, tools, rag, episodic_memory=episodic_memory)

    semantic_cache = SemanticTaskCache(settings, llm)

    redis_client: Any = None
    try:
        import redis.asyncio as aioredis
        redis_client = await aioredis.from_url(settings.redis_url, decode_responses=True)
        await redis_client.ping()
        logger.info("redis_connected")
    except Exception as exc:
        logger.warning("redis_unavailable_at_startup", error=str(exc))

    _state.update({
        "settings": settings,
        "db": db,
        "llm": llm,
        "tools": tools,
        "mcp": mcp,
        "rag": rag,
        "ingestion": ingestion,
        "orchestrator": orchestrator,
        "redis": redis_client,
        "tracer": tracer,
        "semantic_cache": semantic_cache,
        "episodic_memory": episodic_memory,
    })

    logger.info(
        "server_ready",
        provider=settings.llm_provider,
        claude_enabled=settings.is_claude_enabled,
        workspace=str(settings.workspace_dir),
    )

    yield

    await db.close()
    if redis_client:
        await redis_client.aclose()
    await mcp.stop()
    logger.info("server_shutdown")


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Multi-Agent Coder",
    version="0.1.0",
    description="AI coding system with 5 specialised agents",
    lifespan=lifespan,
)

# Middleware registration — must happen here at module level, NOT inside
# a startup event. Order: outermost wrapper runs first on request,
# last on response.
app.add_middleware(IdempotencyMiddleware, redis_url=_startup_settings.redis_url)
app.add_middleware(RateLimitMiddleware, redis_url=_startup_settings.redis_url)
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def ui() -> FileResponse:
    """Serve the web UI."""
    return FileResponse(str(_STATIC_DIR / "index.html"))


# ── Health endpoints ──────────────────────────────────────────────────────────

@app.get("/health")
async def health() -> dict[str, Any]:
    """Liveness check — returns 200 if the process is alive."""
    return {"status": "healthy", "timestamp": datetime.now(timezone.utc).isoformat()}


@app.get("/health/ready")
async def readiness() -> dict[str, Any]:
    """Readiness check — verifies all backing services are reachable."""
    settings: Settings = _state.get("settings", _startup_settings)
    checks: dict[str, bool] = {}

    import httpx

    # Ollama
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            r = await client.get(f"{settings.ollama_base_url}/api/tags")
            checks["ollama"] = r.status_code == 200
    except Exception:
        checks["ollama"] = False

    # PostgreSQL — attempt a lightweight query
    try:
        db: Database = _state["db"]
        await db.list_tasks(limit=1)
        checks["postgres"] = True
    except Exception:
        checks["postgres"] = False

    # Qdrant
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            r = await client.get(f"{settings.qdrant_url}/healthz")
            checks["qdrant"] = r.status_code == 200
    except Exception:
        checks["qdrant"] = False

    # Redis
    try:
        redis = _state.get("redis")
        if redis:
            await redis.ping()
            checks["redis"] = True
        else:
            checks["redis"] = False
    except Exception:
        checks["redis"] = False

    all_ready = all(checks.values())
    if not all_ready:
        raise HTTPException(
            status_code=503,
            detail={"status": "not_ready", "checks": checks},
        )
    return {
        "status": "ready",
        "checks": checks,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ── Task CRUD — CQRS read model (direct PostgreSQL) ──────────────────────────

@app.post("/tasks", status_code=201)
async def create_task(req: CreateTaskRequest) -> dict[str, Any]:
    """Create a new task and persist it to PostgreSQL."""
    task = Task(title=req.title, description=req.description, metadata=req.metadata)
    db: Database = _state["db"]
    await db.save_task(task)
    await db.append_event(task.task_id, "task_created", None, {"title": task.title})
    logger.info("task_created", task_id=str(task.task_id), title=task.title)
    return task.model_dump(mode="json")


@app.get("/tasks")
async def list_tasks(skip: int = 0, limit: int = 50) -> list[dict[str, Any]]:
    """List tasks — CQRS read path: direct PostgreSQL query."""
    db: Database = _state["db"]
    tasks = await db.list_tasks(skip=skip, limit=limit)
    return [t.model_dump(mode="json") for t in tasks]


@app.get("/tasks/{task_id}")
async def get_task(task_id: str) -> dict[str, Any]:
    """Get a task by ID including current status and result."""
    db: Database = _state["db"]
    task = await db.get_task(UUID(task_id))
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    return task.model_dump(mode="json")


@app.get("/tasks/{task_id}/events")
async def get_task_events(task_id: str) -> list[dict[str, Any]]:
    """Replay all events for a task in chronological order (EVENT SOURCING)."""
    db: Database = _state["db"]
    task = await db.get_task(UUID(task_id))
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    events = await db.get_task_events(UUID(task_id))
    return [e.model_dump(mode="json") for e in events]


# ── Task execution — CQRS write path ─────────────────────────────────────────

@app.post("/tasks/{task_id}/run")
async def run_task(task_id: str) -> dict[str, Any]:
    """Kick off async execution of a task through the full agent pipeline.

    Returns immediately; poll GET /tasks/{id} or connect to the WebSocket
    for real-time progress.
    """
    db: Database = _state["db"]
    task = await db.get_task(UUID(task_id))
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")

    if task.status == TaskStatus.EXECUTING:
        raise HTTPException(status_code=409, detail="Task is already running")

    task.status = TaskStatus.EXECUTING
    task.updated_at = datetime.now(timezone.utc)
    await db.save_task(task)
    await db.append_event(task.task_id, "task_started", None, {"title": task.title})

    # Fire and forget — result is written back to PostgreSQL when done
    asyncio.create_task(_run_orchestrator(task))

    return {
        "task_id": task_id,
        "status": task.status.value,
        "message": "Task execution started. Poll GET /tasks/{id} for results.",
    }


async def _run_orchestrator(task: Task) -> None:
    """Background coroutine: runs orchestrator and persists results."""
    db: Database = _state["db"]
    orchestrator: Orchestrator = _state["orchestrator"]
    redis = _state.get("redis")
    tracer: LangfuseTracer = _state["tracer"]
    semantic_cache: SemanticTaskCache = _state["semantic_cache"]
    task_id = str(task.task_id)

    tracer.start_trace(task_id, task.title, task.description)

    async def _emit(event: dict) -> None:
        if redis:
            await publish_event(redis, task_id, event)

    try:
        await _emit({"event": "orchestrator_started", "task_id": task_id})
        result = await orchestrator.run(task, progress_callback=_emit)

        task.status = TaskStatus(result.get("status", TaskStatus.COMPLETED.value))
        task.result = result.get("final_output")
        task.error = result.get("error")
        task.updated_at = datetime.now(timezone.utc)
        await db.save_task(task)
        await db.append_event(task.task_id, "task_completed", None, {
            "status": task.status.value,
            "retry_counts": result.get("retry_counts", {}),
        })
        await _emit({
            "event": "task_completed",
            "status": task.status.value,
            "task_id": task_id,
        })

        # Store result in semantic cache for future similar tasks
        if task.result:
            await semantic_cache.set(task.description, task.result)

        tracer.end_trace(task_id, task.status.value, task.result)
        logger.info("background_task_done", task_id=task_id, status=task.status.value)

    except Exception as exc:
        logger.error("background_task_error", task_id=task_id, error=str(exc))
        task.status = TaskStatus.FAILED
        task.error = str(exc)
        task.updated_at = datetime.now(timezone.utc)
        await db.save_task(task)
        await _emit({
            "event": "task_failed",
            "error": str(exc),
            "task_id": task_id,
        })
        tracer.end_trace(task_id, "failed")


# ── Combined create-and-run ───────────────────────────────────────────────────

@app.post("/tasks/run", status_code=202)
async def create_and_run_task(req: CreateTaskRequest) -> dict[str, Any]:
    """Create a task and immediately start execution.

    Returns ``task_id`` and ``stream_url`` so the caller can open the SSE
    stream right away without a separate create → run dance.

    Checks the semantic cache first — if a similar task was solved before,
    returns the cached result immediately without running the agent pipeline.
    """
    settings: Settings = _state["settings"]
    db: Database = _state["db"]
    task = Task(title=req.title, description=req.description, metadata=req.metadata)

    # ── Semantic cache check ─────────────────────────────────────────────────
    semantic_cache: SemanticTaskCache = _state["semantic_cache"]
    cached_result = await semantic_cache.get(req.description)
    if cached_result is not None:
        task.status = TaskStatus.COMPLETED
        task.result = cached_result
        task.updated_at = datetime.now(timezone.utc)
        await db.save_task(task)
        await db.append_event(task.task_id, "task_completed", None, {"cache_hit": True})
        logger.info("semantic_cache_served", task_id=str(task.task_id))
        return {
            "task_id": str(task.task_id),
            "status": task.status.value,
            "stream_url": f"/tasks/{task.task_id}/stream",
            "cache_hit": True,
        }

    # ── Normal execution ─────────────────────────────────────────────────────
    await db.save_task(task)
    await db.append_event(task.task_id, "task_created", None, {"title": task.title})

    task.status = TaskStatus.EXECUTING
    task.updated_at = datetime.now(timezone.utc)
    await db.save_task(task)

    if settings.celery_enabled:
        try:
            from src.worker.tasks import orchestrate_task
            orchestrate_task.delay(task.model_dump(mode="json"))
            logger.info("celery_task_dispatched", task_id=str(task.task_id))
        except Exception as exc:
            logger.warning("celery_dispatch_failed_falling_back", error=str(exc))
            asyncio.create_task(_run_orchestrator(task))
    else:
        asyncio.create_task(_run_orchestrator(task))

    return {
        "task_id": str(task.task_id),
        "status": task.status.value,
        "stream_url": f"/tasks/{task.task_id}/stream",
        "cache_hit": False,
    }


# ── SSE streaming ─────────────────────────────────────────────────────────────

@app.get("/tasks/{task_id}/stream")
async def stream_task_events(task_id: str) -> StreamingResponse:
    """Server-Sent Events stream of real-time agent progress for a task.

    Each event is a JSON object on a ``data:`` line followed by two newlines.
    The stream closes when the task reaches a terminal state (completed/failed).

    Falls back to DB polling when Redis is unavailable.
    """
    db: Database = _state["db"]
    task = await db.get_task(UUID(task_id))
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")

    redis = _state.get("redis")

    async def _redis_stream() -> AsyncIterator[str]:
        pubsub = redis.pubsub()
        channel = task_channel(task_id)
        await pubsub.subscribe(channel)
        try:
            # If task already finished before we subscribed, flush a terminal event
            current = await db.get_task(UUID(task_id))
            if current and current.status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.BLOCKED):
                payload = json.dumps({
                    "event": "task_completed",
                    "status": current.status.value,
                    "task_id": task_id,
                })
                yield f"data: {payload}\n\n"
                return

            async for message in pubsub.listen():
                if message["type"] != "message":
                    continue
                yield f"data: {message['data']}\n\n"
                try:
                    data = json.loads(message["data"])
                    if data.get("event") in ("task_completed", "task_failed"):
                        break
                    if data.get("status") in ("completed", "failed", "blocked"):
                        break
                except Exception:
                    pass
        finally:
            try:
                await pubsub.unsubscribe(channel)
            except Exception:
                pass

    async def _poll_stream() -> AsyncIterator[str]:
        """Fallback: poll DB every second when Redis is unavailable."""
        last_status = None
        for _ in range(600):  # max 10 minutes
            await asyncio.sleep(1)
            current = await db.get_task(UUID(task_id))
            if current is None:
                break
            if current.status.value != last_status:
                last_status = current.status.value
                payload = json.dumps({
                    "event": "status_update",
                    "status": current.status.value,
                    "task_id": task_id,
                })
                yield f"data: {payload}\n\n"
                if current.status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.BLOCKED):
                    break

    generator = _redis_stream() if redis else _poll_stream()
    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── RAG ingestion ─────────────────────────────────────────────────────────────

@app.post("/rag/ingest")
async def ingest_codebase(req: IngestRequest) -> dict[str, Any]:
    """Trigger RAG ingestion for a directory path on the server."""
    pipeline: CodeIngestionPipeline = _state["ingestion"]
    try:
        stats = await pipeline.ingest_directory(req.directory, req.extensions)
        return {
            "status": "completed",
            "directory": req.directory,
            "stats": stats,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.error("rag_ingest_failed", directory=req.directory, error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))


# ── Metrics ───────────────────────────────────────────────────────────────────

@app.get("/metrics")
async def metrics():
    """Prometheus-format metrics."""
    from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
    from fastapi.responses import Response
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ── WebSocket ─────────────────────────────────────────────────────────────────

@app.websocket("/ws/tasks/{task_id}")
async def websocket_task(websocket: WebSocket, task_id: str) -> None:
    """Stream real-time agent status events for a task via Redis Pub/Sub."""
    await websocket_task_handler(websocket, task_id, _startup_settings.redis_url)
