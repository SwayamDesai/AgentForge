"""Celery tasks for async orchestrator execution.

Each task deserializes the Task object, initialises its own resources
(DB, MCP, LLM, orchestrator), runs the full agent pipeline, writes results
back to PostgreSQL, and publishes SSE events via Redis — identical behaviour
to the asyncio.create_task path but decoupled from the HTTP process.

The worker process is started separately:
    uv run celery -A src.worker.app worker --loglevel=info
"""

from __future__ import annotations

import asyncio
from typing import Any

import structlog

from src.worker.app import celery_app

logger = structlog.get_logger(__name__)


@celery_app.task(
    bind=True,
    name="src.worker.tasks.orchestrate_task",
    max_retries=0,
    acks_late=True,
)
def orchestrate_task(
    self: Any, task_dict: dict[str, Any], resume: bool = False
) -> dict[str, Any]:
    """Celery entry point — bridges sync Celery into async orchestrator."""
    return asyncio.run(_async_run(task_dict, resume=resume, job_id=str(self.request.id)))


async def _async_run(
    task_dict: dict[str, Any], *, resume: bool = False, job_id: str = "celery"
) -> dict[str, Any]:
    """Initialise all resources fresh and run the orchestrator pipeline."""
    from datetime import datetime, timezone

    import redis.asyncio as aioredis

    from src.core.config import Settings
    from src.core.database import Database
    from src.core.llm import LLMProvider
    from src.core.models import Task, TaskStatus
    from src.execution import ExecutionState, open_checkpointer
    from src.cache.semantic import SemanticInferenceCache
    from src.approvals.service import ApprovalService, RedisApprovalStore, resolve_approval_signing_key
    from src.mcp.client import MCPClientManager
    from src.memory.service import MemoryService
    from src.memory.store import QdrantMemoryStore
    from src.memory.working import WorkingMemory
    from src.observability.tracing import LangfuseTracer
    from src.orchestrator.graph import Orchestrator
    from src.orchestrator.graph import OrchestrationCancelled
    from src.observability.task_telemetry import stage_progress
    from src.rag.retriever import RAGRetriever
    from src.tools.registry import ToolRegistry
    from src.api.websocket import publish_event

    settings = Settings()
    task = Task.model_validate(task_dict)
    task_id = str(task.task_id)

    logger.info("celery_task_started", task_id=task_id)

    # Fresh resource init per worker task
    db = Database(settings)
    await db.init_db()
    if not await db.claim_execution(task.task_id, f"celery:{job_id}"):
        await db.close()
        return {"status": "claim_skipped", "task_id": task_id}
    checkpoint_context = open_checkpointer(settings)
    checkpointer = await checkpoint_context.__aenter__()

    tracer = LangfuseTracer(settings)
    tracer.start_trace(task_id, task.title, task.description)

    llm = LLMProvider(settings, tracer=tracer)
    semantic_cache = SemanticInferenceCache(settings, llm)
    llm.attach_semantic_cache(semantic_cache)

    mcp = MCPClientManager(settings)
    await mcp.start()
    fallback = ToolRegistry(str(settings.workspace_dir))
    tools = mcp if mcp.get_tool_names() else fallback

    rag = RAGRetriever(settings, llm, db)
    memory_service = None
    if settings.memory_enabled:
        memory_service = MemoryService(
            WorkingMemory(settings.redis_url, settings.memory_working_ttl_seconds),
            QdrantMemoryStore(settings, llm),
            top_k=settings.memory_top_k,
            min_similarity=settings.memory_min_similarity,
            max_context_chars=settings.memory_max_context_chars,
            episodic_ttl_days=settings.memory_episodic_ttl_days,
            semantic_ttl_days=settings.memory_semantic_ttl_days,
            procedural_ttl_days=settings.memory_procedural_ttl_days,
        )
    redis_client = None
    try:
        redis_client = await aioredis.from_url(settings.redis_url, decode_responses=True)
        await redis_client.ping()
    except Exception:
        redis_client = None

    approval_service = None
    if redis_client:
        approval_service = ApprovalService(
            RedisApprovalStore(redis_client),
            resolve_approval_signing_key(
                settings.approval_signing_key, settings.approval_signing_key_file
            ),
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

    async def _emit(event: dict[str, Any]) -> None:
        node = str(event.get("node") or event.get("event") or "running")
        await db.heartbeat_execution(task.task_id, node, stage_progress(node))
        await db.append_event(task.task_id, "orchestrator_progress", None, event)
        if redis_client:
            try:
                await publish_event(redis_client, task_id, event)
            except Exception:
                pass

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
        logger.info("celery_task_done", task_id=task_id, status=task.status.value)
        return {"status": task.status.value, "task_id": task_id}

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
        return {"status": "cancelled", "task_id": task_id}
    except Exception as exc:
        logger.error("celery_task_error", task_id=task_id, error=str(exc))
        task.status = TaskStatus.FAILED
        task.error = str(exc)
        task.updated_at = datetime.now(timezone.utc)
        await db.save_task(task)
        await db.finish_execution(task.task_id, ExecutionState.FAILED, error=str(exc))
        await db.append_event(task.task_id, "task_failed", None, {"error": str(exc)})
        await _emit({"event": "task_failed", "error": str(exc), "task_id": task_id})
        tracer.end_trace(task_id, "failed")
        raise

    finally:
        tracer.flush()
        if memory_service:
            await memory_service.close()
        await semantic_cache.close()
        await db.close()
        await mcp.stop()
        await checkpoint_context.__aexit__(None, None, None)
        if redis_client:
            await redis_client.aclose()
