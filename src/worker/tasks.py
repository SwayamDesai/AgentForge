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
def orchestrate_task(self: Any, task_dict: dict[str, Any]) -> dict[str, Any]:
    """Celery entry point — bridges sync Celery into async orchestrator."""
    return asyncio.run(_async_run(task_dict))


async def _async_run(task_dict: dict[str, Any]) -> dict[str, Any]:
    """Initialise all resources fresh and run the orchestrator pipeline."""
    from datetime import datetime, timezone

    import redis.asyncio as aioredis

    from src.core.config import Settings
    from src.core.database import Database
    from src.core.llm import LLMProvider
    from src.core.models import Task, TaskStatus
    from src.mcp.client import MCPClientManager
    from src.observability.tracing import LangfuseTracer
    from src.orchestrator.graph import Orchestrator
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

    tracer = LangfuseTracer(settings)
    tracer.start_trace(task_id, task.title, task.description)

    llm = LLMProvider(settings, tracer=tracer)

    mcp = MCPClientManager(settings)
    await mcp.start()
    fallback = ToolRegistry(str(settings.workspace_dir))
    tools = mcp if mcp.get_tool_names() else fallback

    rag = RAGRetriever(settings, llm)
    orchestrator = Orchestrator(settings, llm, tools, rag)

    redis_client = None
    try:
        redis_client = await aioredis.from_url(settings.redis_url, decode_responses=True)
    except Exception:
        pass

    async def _emit(event: dict[str, Any]) -> None:
        if redis_client:
            try:
                await publish_event(redis_client, task_id, event)
            except Exception:
                pass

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

        tracer.end_trace(task_id, task.status.value, task.result)
        logger.info("celery_task_done", task_id=task_id, status=task.status.value)
        return {"status": task.status.value, "task_id": task_id}

    except Exception as exc:
        logger.error("celery_task_error", task_id=task_id, error=str(exc))
        task.status = TaskStatus.FAILED
        task.error = str(exc)
        task.updated_at = datetime.now(timezone.utc)
        await db.save_task(task)
        await _emit({"event": "task_failed", "error": str(exc), "task_id": task_id})
        tracer.end_trace(task_id, "failed")
        raise

    finally:
        tracer.flush()
        await db.close()
        await mcp.stop()
        if redis_client:
            await redis_client.aclose()
