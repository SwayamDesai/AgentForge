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
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Literal
from uuid import UUID, uuid4

import structlog
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from src.core.config import Settings
from src.core.database import Database
from src.core.llm import LLMProvider
from src.core.models import Task, TaskStatus
from src.tools.registry import ToolRegistry
from src.mcp.client import MCPClientManager
from src.rag.retriever import RAGRetriever
from src.rag.repository_index import RepositoryIndexingPipeline
from src.orchestrator.graph import Orchestrator
from src.orchestrator.graph import OrchestrationCancelled
from src.observability.tracing import LangfuseTracer
from src.cache.semantic import SemanticInferenceCache
from src.memory.service import MemoryService
from src.memory.store import QdrantMemoryStore
from src.memory.working import WorkingMemory
from src.api.middleware import (
    IdempotencyMiddleware,
    LocalOnlyMiddleware,
    RateLimitMiddleware,
    RequestLoggingMiddleware,
)
from src.api.websocket import websocket_task_handler, publish_event, task_channel
from src.repository.service import RepositoryConflictError, RepositoryError, RepositoryService
from src.approvals.models import ApprovalDecision
from src.approvals.service import (
    ApprovalService, InMemoryApprovalStore, RedisApprovalStore,
    resolve_approval_signing_key,
)
from src.execution import ExecutionState, open_checkpointer
from src.observability.task_telemetry import build_task_telemetry, stage_progress

logger = structlog.get_logger(__name__)

# ── Pydantic request/response models ─────────────────────────────────────────

class CreateTaskRequest(BaseModel):
    title: str
    description: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    workspace_mode: Literal["repository", "scratch"] = "repository"
    repository_id: str | None = None

    @model_validator(mode="after")
    def require_repository(self) -> "CreateTaskRequest":
        if self.workspace_mode == "repository" and not self.repository_id:
            raise ValueError("repository_id is required for repository tasks")
        if "_agentforge" in self.metadata:
            raise ValueError("metadata key '_agentforge' is reserved")
        return self


class IngestRequest(BaseModel):
    repository_id: str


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
    checkpoint_context = open_checkpointer(settings)
    checkpointer = await checkpoint_context.__aenter__()

    tracer = LangfuseTracer(settings)
    llm = LLMProvider(settings, tracer=tracer)
    semantic_cache = SemanticInferenceCache(settings, llm)
    llm.attach_semantic_cache(semantic_cache)

    # Start MCP client manager (filesystem + optional GitHub/Playwright servers)
    mcp = MCPClientManager(settings)
    await mcp.start()

    # Keep ToolRegistry as fallback if MCP fails to start any tools
    fallback_tools = ToolRegistry(str(settings.workspace_dir))
    tools = mcp if mcp.get_tool_names() else fallback_tools

    rag = RAGRetriever(settings, llm, db)
    repository_index = RepositoryIndexingPipeline(settings, llm, db)

    memory_service: MemoryService | None = None
    if settings.memory_enabled:
        try:
            memory_service = MemoryService(
                WorkingMemory(
                    settings.redis_url, settings.memory_working_ttl_seconds
                ),
                QdrantMemoryStore(settings, llm),
                top_k=settings.memory_top_k,
                min_similarity=settings.memory_min_similarity,
                max_context_chars=settings.memory_max_context_chars,
                episodic_ttl_days=settings.memory_episodic_ttl_days,
                semantic_ttl_days=settings.memory_semantic_ttl_days,
                procedural_ttl_days=settings.memory_procedural_ttl_days,
            )
            logger.info("four_layer_memory_enabled")
        except Exception as exc:
            logger.warning("memory_service_unavailable", error=str(exc))

    repositories = RepositoryService(settings)

    redis_client: Any = None
    try:
        import redis.asyncio as aioredis
        redis_client = await aioredis.from_url(settings.redis_url, decode_responses=True)
        await redis_client.ping()
        logger.info("redis_connected")
    except Exception as exc:
        logger.warning("redis_unavailable_at_startup", error=str(exc))

    approval_store = RedisApprovalStore(redis_client) if redis_client else InMemoryApprovalStore()
    approval_key = resolve_approval_signing_key(
        settings.approval_signing_key, settings.approval_signing_key_file
    )
    approval_service = ApprovalService(
        approval_store,
        approval_key if redis_client else "",
        ttl_seconds=settings.approval_ttl_seconds,
        wait_seconds=settings.approval_wait_seconds,
        poll_seconds=settings.approval_poll_seconds,
    )
    orchestrator = Orchestrator(
        settings, llm, tools, rag,
        memory_service=memory_service,
        approval_service=approval_service,
        checkpointer=checkpointer,
    )

    _state.update({
        "settings": settings,
        "db": db,
        "llm": llm,
        "tools": tools,
        "mcp": mcp,
        "rag": rag,
        "repository_index": repository_index,
        "orchestrator": orchestrator,
        "redis": redis_client,
        "tracer": tracer,
        "semantic_cache": semantic_cache,
        "memory_service": memory_service,
        "repositories": repositories,
        "approvals": approval_service,
        "checkpoint_context": checkpoint_context,
        "running_tasks": {},
    })

    if settings.execution_recover_on_startup:
        recovered = await db.recover_stale_executions(
            settings.execution_stale_after_seconds
        )
        for recovered_execution in recovered:
            recovered_id = recovered_execution.task_id
            recovered_task = await db.get_task(recovered_id)
            if recovered_task:
                await db.append_event(
                    recovered_id, "execution_recovered", None,
                    {
                        "reason": "pending queue item or stale worker heartbeat",
                        "resume": recovered_execution.resume_requested,
                    },
                )
                await _dispatch_task(
                    recovered_task,
                    resume=recovered_execution.resume_requested,
                )

    logger.info(
        "server_ready",
        provider=settings.llm_provider,
        claude_enabled=settings.is_claude_enabled,
        workspace=str(settings.workspace_dir),
    )

    yield

    running = list(_state.get("running_tasks", {}).values())
    for background in running:
        background.cancel()
    if running:
        await asyncio.gather(*running, return_exceptions=True)
    if memory_service:
        await memory_service.close()
    await semantic_cache.close()
    await llm.aclose()
    await db.close()
    if redis_client:
        await redis_client.aclose()
    await mcp.stop()
    await checkpoint_context.__aexit__(None, None, None)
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
app.add_middleware(LocalOnlyMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_startup_settings.api_allowed_origins,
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


@app.get("/metrics/inference")
async def inference_metrics() -> dict[str, int]:
    """Process-local routing, batching, cache and token-savings counters."""
    llm: LLMProvider = _state["llm"]
    return llm.metrics_snapshot()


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

@app.get("/repositories")
async def list_repositories() -> list[dict[str, Any]]:
    """Discover valid Git repositories below server-configured roots."""
    repositories: RepositoryService = _state["repositories"]
    return [
        {
            "repository_id": item.repository_id,
            "name": item.name,
            "branch": item.branch,
            "head_commit": item.head_commit,
            "dirty": item.dirty,
            "change_count": len(item.changes),
        }
        for item in await repositories.discover()
    ]


async def _task_from_request(req: CreateTaskRequest) -> Task:
    metadata = dict(req.metadata)
    context: dict[str, Any] = {"workspace_mode": req.workspace_mode}
    if req.workspace_mode == "repository":
        repositories: RepositoryService = _state["repositories"]
        try:
            repository = await repositories.get(req.repository_id or "")
        except RepositoryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        context["repository"] = {
            "repository_id": repository.repository_id,
            "base_revision": repository.head_commit,
            "dirty_at_selection": repository.dirty,
        }
    metadata["_agentforge"] = context
    return Task(title=req.title, description=req.description, metadata=metadata)


async def _prepare_task_workspace(task: Task) -> Task:
    context = dict(task.metadata.get("_agentforge", {}))
    if context.get("workspace_mode") != "repository":
        return task
    selection = context.get("repository", {})
    repositories: RepositoryService = _state["repositories"]
    try:
        worktree = await repositories.create_worktree(
            selection.get("repository_id", ""),
            task.task_id,
            selection.get("base_revision", ""),
        )
    except RepositoryConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RepositoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    context["workspace_prefix"] = worktree.workspace_prefix
    context["worktree"] = {
        "base_revision": worktree.base_revision,
        "path": str(worktree.path),
    }
    repository_index: RepositoryIndexingPipeline = _state["repository_index"]
    indexed = await repository_index.index_repository(
        worktree.path,
        worktree.repository.repository_id,
        worktree.base_revision,
    )
    manifest = indexed["manifest"]
    test_inventory = manifest.get("tests", {})
    context["repository_index"] = {
        "generation": indexed["generation"],
        "index_signature": indexed["index_signature"],
        "cache_hit": indexed["cache_hit"],
        "stats": indexed.get("stats", {}),
    }
    context["repository_summary"] = {
        "languages": manifest.get("languages", [])[:8],
        "dependencies": manifest.get("dependencies", [])[:30],
        "entry_points": manifest.get("entry_points", [])[:15],
        "tests": {
            "files": test_inventory.get("files", [])[:40],
            "frameworks": test_inventory.get("frameworks", []),
            "config_files": test_inventory.get("config_files", [])[:20],
            "commands": test_inventory.get("commands", [])[:10],
        },
        "components": manifest.get("components", [])[:20],
        "important_files": manifest.get("important_files", [])[:20],
        "warnings": manifest.get("warnings", [])[:10],
    }
    return task.model_copy(update={"metadata": {**task.metadata, "_agentforge": context}})

@app.post("/tasks", status_code=201)
async def create_task(req: CreateTaskRequest) -> dict[str, Any]:
    """Create a new task and persist it to PostgreSQL."""
    task = await _task_from_request(req)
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


@app.get("/tasks/{task_id}/telemetry")
async def get_task_telemetry(task_id: str) -> dict[str, Any]:
    task_uuid = UUID(task_id)
    db: Database = _state["db"]
    task = await db.get_task(task_uuid)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    execution = await db.get_execution(task_uuid)
    events = await db.get_task_events(task_uuid)
    approvals = await _state["approvals"].list_task(task_uuid)
    pending = sum(item.status.value == "pending" for item in approvals)
    llm: LLMProvider = _state["llm"]
    telemetry = build_task_telemetry(
        task,
        execution,
        events,
        live_inference=llm.task_metrics_snapshot(task_id),
        pending_approvals=pending,
    )
    return telemetry.model_dump(mode="json")


@app.get("/tasks/{task_id}/approvals")
async def list_task_approvals(task_id: str) -> list[dict[str, Any]]:
    """List safe, token-free approval records for one existing task."""
    task_uuid = UUID(task_id)
    if await _state["db"].get_task(task_uuid) is None:
        raise HTTPException(status_code=404, detail="Task not found")
    items = await _state["approvals"].list_task(task_uuid)
    return [item.model_dump(mode="json") for item in items]


async def _decide_approval(task_id: str, approval_id: str, decision: ApprovalDecision) -> dict[str, str]:
    task_uuid = UUID(task_id)
    if await _state["db"].get_task(task_uuid) is None:
        raise HTTPException(status_code=404, detail="Task not found")
    expected = decision.approve
    ok = await _state["approvals"].decide(
        task_uuid, UUID(approval_id), expected, decision.decided_by
    )
    if not ok:
        raise HTTPException(status_code=409, detail="Approval is missing, expired, cross-task, or already decided")
    return {"status": "approved" if expected else "rejected"}


@app.post("/tasks/{task_id}/approvals/{approval_id}/approve")
async def approve_action(task_id: str, approval_id: str, decision: ApprovalDecision) -> dict[str, str]:
    if not decision.approve:
        raise HTTPException(status_code=422, detail="approve must be true")
    return await _decide_approval(task_id, approval_id, decision)


@app.post("/tasks/{task_id}/approvals/{approval_id}/reject")
async def reject_action(task_id: str, approval_id: str, decision: ApprovalDecision) -> dict[str, str]:
    if decision.approve:
        raise HTTPException(status_code=422, detail="approve must be false")
    return await _decide_approval(task_id, approval_id, decision)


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

    if task.status != TaskStatus.PENDING:
        raise HTTPException(status_code=409, detail=f"Task cannot start from status {task.status.value}")

    task = await _prepare_task_workspace(task)
    if not await db.claim_pending_task(task.task_id):
        raise HTTPException(status_code=409, detail="Task was already claimed by another request")
    task.status = TaskStatus.EXECUTING
    task.updated_at = datetime.now(timezone.utc)
    await db.save_task(task)
    await db.append_event(task.task_id, "task_started", None, {"title": task.title})
    await db.enqueue_execution(task.task_id)
    await _dispatch_task(task)

    return {
        "task_id": task_id,
        "status": task.status.value,
        "message": "Task execution started. Poll GET /tasks/{id} for results.",
    }


async def _dispatch_task(task: Task, *, resume: bool = False) -> None:
    """Dispatch through Celery when enabled, otherwise use a recoverable local lease."""
    settings: Settings = _state["settings"]
    db: Database = _state["db"]
    task_id = str(task.task_id)
    if settings.celery_enabled:
        try:
            from src.worker.tasks import orchestrate_task
            queued = orchestrate_task.delay(task.model_dump(mode="json"), resume)
            await db.set_execution_job(task.task_id, str(queued.id))
            logger.info("celery_task_dispatched", task_id=task_id, resume=resume)
            return
        except Exception as exc:
            logger.warning("celery_dispatch_failed_falling_back", error=str(exc))
    background = asyncio.create_task(_run_orchestrator(task, resume=resume))
    running: dict[str, asyncio.Task[Any]] = _state.setdefault("running_tasks", {})
    running[task_id] = background
    background.add_done_callback(lambda _: running.pop(task_id, None))


async def _run_orchestrator(task: Task, *, resume: bool = False) -> None:
    """Background coroutine: runs orchestrator and persists results."""
    db: Database = _state["db"]
    orchestrator: Orchestrator = _state["orchestrator"]
    redis = _state.get("redis")
    tracer: LangfuseTracer = _state["tracer"]
    task_id = str(task.task_id)
    worker_id = f"api:{os.getpid()}"

    if not await db.claim_execution(task.task_id, worker_id):
        logger.info("execution_claim_skipped", task_id=task_id)
        return

    tracer.start_trace(task_id, task.title, task.description)

    async def _emit(event: dict[str, Any]) -> None:
        node = str(event.get("node") or event.get("event") or "running")
        await db.heartbeat_execution(task.task_id, node, stage_progress(node))
        await db.append_event(task.task_id, "orchestrator_progress", None, event)
        if redis:
            await publish_event(redis, task_id, event)

    async def _cancelled() -> bool:
        return await db.cancellation_requested(task.task_id)

    try:
        await _emit({"event": "orchestrator_started", "task_id": task_id})
        result = await orchestrator.run(
            task,
            progress_callback=_emit,
            resume=resume,
            cancellation_check=_cancelled,
        )

        task.status = TaskStatus(result.get("status", TaskStatus.COMPLETED.value))
        task.result = result.get("final_output")
        task.error = result.get("error")
        task.updated_at = datetime.now(timezone.utc)
        await db.save_task(task)
        await db.append_event(task.task_id, "task_completed", None, {
            "status": task.status.value,
            "retry_counts": result.get("retry_counts", {}),
        })
        await db.finish_execution(
            task.task_id,
            ExecutionState.SUCCEEDED
            if task.status == TaskStatus.COMPLETED
            else ExecutionState.FAILED,
            error=task.error,
        )
        await _emit({
            "event": "task_completed",
            "status": task.status.value,
            "task_id": task_id,
        })

        tracer.end_trace(task_id, task.status.value, task.result)
        logger.info("background_task_done", task_id=task_id, status=task.status.value)

    except OrchestrationCancelled:
        task.status = TaskStatus.CANCELLED
        task.error = "Cancelled by operator"
        task.updated_at = datetime.now(timezone.utc)
        await db.save_task(task)
        await db.finish_execution(
            task.task_id, ExecutionState.CANCELLED, error=task.error
        )
        await db.append_event(
            task.task_id, "task_cancelled", None, {"reason": task.error}
        )
        await _emit({"event": "task_cancelled", "status": "cancelled", "task_id": task_id})
        tracer.end_trace(task_id, "cancelled")
    except asyncio.CancelledError:
        await db.append_event(
            task.task_id, "execution_interrupted", None,
            {"reason": "executor process stopped; checkpoint retained"},
        )
        raise
    except Exception as exc:
        logger.error("background_task_error", task_id=task_id, error=str(exc))
        task.status = TaskStatus.FAILED
        task.error = str(exc)
        task.updated_at = datetime.now(timezone.utc)
        await db.save_task(task)
        await db.finish_execution(task.task_id, ExecutionState.FAILED, error=str(exc))
        await db.append_event(
            task.task_id, "task_failed", None, {"error": str(exc)}
        )
        await _emit({
            "event": "task_failed",
            "error": str(exc),
            "task_id": task_id,
        })
        tracer.end_trace(task_id, "failed")


@app.post("/tasks/{task_id}/cancel", status_code=202)
async def cancel_task(task_id: str) -> dict[str, Any]:
    task_uuid = UUID(task_id)
    db: Database = _state["db"]
    task = await db.get_task(task_uuid)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    execution = await db.get_execution(task_uuid)
    if not execution or not await db.request_cancellation(task_uuid):
        raise HTTPException(status_code=409, detail="Task is not queued or running")
    background = _state.get("running_tasks", {}).get(task_id)
    cancel_immediately = execution.state == ExecutionState.QUEUED or background is not None
    if execution.state == ExecutionState.QUEUED and execution.queue_job_id:
        try:
            from src.worker.app import celery_app
            celery_app.control.revoke(execution.queue_job_id, terminate=False)
        except Exception as exc:
            logger.warning("queued_job_revoke_failed", task_id=task_id, error=str(exc))
    if background:
        background.cancel()
    if cancel_immediately:
        task.status = TaskStatus.CANCELLED
        task.error = "Cancelled by operator"
        task.updated_at = datetime.now(timezone.utc)
        await db.save_task(task)
        await db.finish_execution(task_uuid, ExecutionState.CANCELLED, error=task.error)
        await db.append_event(task_uuid, "task_cancelled", None, {"reason": task.error})
    return {"task_id": task_id, "status": "cancellation_requested"}


@app.post("/tasks/{task_id}/resume", status_code=202)
async def resume_task(task_id: str) -> dict[str, Any]:
    task_uuid = UUID(task_id)
    db: Database = _state["db"]
    task = await db.get_task(task_uuid)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    if task.status not in {TaskStatus.CANCELLED, TaskStatus.FAILED, TaskStatus.BLOCKED}:
        raise HTTPException(status_code=409, detail="Only interrupted terminal tasks can resume")
    orchestrator: Orchestrator = _state["orchestrator"]
    resumable = getattr(orchestrator, "has_resumable_checkpoint", None)
    if resumable is None or not await resumable(task_id):
        raise HTTPException(status_code=409, detail="No unfinished durable checkpoint exists")
    task.status = TaskStatus.EXECUTING
    task.error = None
    task.updated_at = datetime.now(timezone.utc)
    await db.save_task(task)
    await db.enqueue_execution(task_uuid, resume=True)
    await db.append_event(task_uuid, "task_resumed", None, {})
    await _dispatch_task(task, resume=True)
    return {"task_id": task_id, "status": "executing", "resumed": True}


# ── Combined create-and-run ───────────────────────────────────────────────────

@app.post("/tasks/run", status_code=202)
async def create_and_run_task(req: CreateTaskRequest) -> dict[str, Any]:
    """Create a task and immediately start execution.

    Returns ``task_id`` and ``stream_url`` so the caller can open the SSE
    stream right away without a separate create → run dance.

    Coding lifecycle results are never served from semantic cache.
    """
    db: Database = _state["db"]
    task = await _task_from_request(req)

    # ── Normal execution ─────────────────────────────────────────────────────
    await db.save_task(task)
    await db.append_event(task.task_id, "task_created", None, {"title": task.title})

    task = await _prepare_task_workspace(task)
    if not await db.claim_pending_task(task.task_id):
        raise HTTPException(status_code=409, detail="Task was already claimed by another request")
    task.status = TaskStatus.EXECUTING
    task.updated_at = datetime.now(timezone.utc)
    await db.save_task(task)
    await db.enqueue_execution(task.task_id)
    await db.append_event(task.task_id, "task_started", None, {"title": task.title})
    await _dispatch_task(task)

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
            if current and current.status in (
                TaskStatus.COMPLETED, TaskStatus.FAILED,
                TaskStatus.BLOCKED, TaskStatus.CANCELLED,
            ):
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
                    if data.get("status") in ("completed", "failed", "blocked", "cancelled"):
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
                if current.status in (
                    TaskStatus.COMPLETED, TaskStatus.FAILED,
                    TaskStatus.BLOCKED, TaskStatus.CANCELLED,
                ):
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
    """Index a configured repository at its exact current Git revision."""
    repositories: RepositoryService = _state["repositories"]
    pipeline: RepositoryIndexingPipeline = _state["repository_index"]
    worktree = None
    try:
        repository = await repositories.get(req.repository_id)
        worktree = await repositories.create_worktree(
            repository.repository_id, uuid4(), repository.head_commit
        )
        indexed = await pipeline.index_repository(
            worktree.path, repository.repository_id, repository.head_commit
        )
        return {
            "status": "completed",
            "repository_id": repository.repository_id,
            "revision": repository.head_commit,
            "generation": indexed["generation"],
            "cache_hit": indexed["cache_hit"],
            "stats": indexed.get("stats", {}),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except RepositoryError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.error("rag_ingest_failed", repository_id=req.repository_id, error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        if worktree is not None:
            try:
                await repositories.remove_worktree(worktree)
            except RepositoryError as exc:
                logger.warning("rag_worktree_cleanup_failed", error=str(exc))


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
