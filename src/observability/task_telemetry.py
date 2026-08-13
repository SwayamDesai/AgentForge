"""Deterministic task-level observability read model."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from src.core.models import Task, TaskEvent
from src.execution.control import ExecutionRecord


STAGE_PROGRESS = {
    "planning": 12.5,
    "coding": 32.5,
    "checks": 45.0,
    "review": 57.5,
    "test": 77.5,
    "repair": 40.0,
    "finalize": 100.0,
    "blocked": 100.0,
}


class TaskTelemetry(BaseModel):
    task_id: str
    status: str
    execution_state: str | None
    current_stage: str | None
    progress_percent: float = Field(ge=0, le=100)
    elapsed_seconds: float = Field(ge=0)
    estimated_seconds_remaining: float | None = Field(default=None, ge=0)
    execution_attempt: int = Field(ge=0)
    model_calls: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    consumed_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0)
    cache_hits: int = Field(ge=0)
    estimated_tokens_saved: int = Field(ge=0)
    provider_fallbacks: int = Field(ge=0)
    rate_limit_retries: int = Field(ge=0)
    rate_limit_exhaustions: int = Field(ge=0)
    rate_limit_paced_calls: int = Field(ge=0)
    rate_limit_paced_seconds: float = Field(ge=0)
    tool_calls: int = Field(ge=0)
    tool_successes: int = Field(ge=0)
    tool_failures: int = Field(ge=0)
    tool_cache_hits: int = Field(ge=0)
    approval_pending: int = Field(ge=0)
    repair_attempts: int = Field(ge=0)
    failures: list[dict[str, Any]] = Field(default_factory=list)
    recent_events: list[dict[str, Any]] = Field(default_factory=list)


def build_task_telemetry(
    task: Task,
    execution: ExecutionRecord | None,
    events: list[TaskEvent],
    *,
    live_inference: dict[str, Any] | None = None,
    pending_approvals: int = 0,
) -> TaskTelemetry:
    result = task.result if isinstance(task.result, dict) else {}
    inference = dict(live_inference or {})
    inference.update(result.get("inference") or {})
    observations = result.get("tool_observations") or []
    current_stage = execution.current_stage if execution else None
    progress = execution.progress_percent if execution else 0.0
    started = execution.started_at if execution else task.created_at
    ended = execution.finished_at if execution else None
    elapsed = max(
        0.0,
        ((ended or datetime.now(timezone.utc)) - started).total_seconds()
        if started else 0.0,
    )
    eta = None
    if 0 < progress < 100:
        eta = max(0.0, elapsed * (100.0 - progress) / progress)
    failures = _failures(task, events, observations)
    return TaskTelemetry(
        task_id=str(task.task_id),
        status=task.status.value,
        execution_state=execution.state.value if execution else None,
        current_stage=current_stage,
        progress_percent=round(progress, 1),
        elapsed_seconds=round(elapsed, 1),
        estimated_seconds_remaining=round(eta, 1) if eta is not None else None,
        execution_attempt=execution.attempt if execution else 0,
        model_calls=int(inference.get("provider_calls", inference.get("calls", 0))),
        input_tokens=int(inference.get("input_tokens", 0)),
        output_tokens=int(inference.get("output_tokens", 0)),
        consumed_tokens=int(inference.get("consumed_tokens", 0)),
        cost_usd=float(inference.get("cost_micro_usd", 0)) / 1_000_000,
        cache_hits=int(inference.get("exact_cache_hits", 0))
        + int(inference.get("semantic_cache_hits", 0)),
        estimated_tokens_saved=int(inference.get("estimated_prompt_tokens_saved", 0)),
        provider_fallbacks=int(inference.get("fallbacks", 0)),
        rate_limit_retries=int(inference.get("rate_limit_retries", 0)),
        rate_limit_exhaustions=int(inference.get("rate_limit_exhaustions", 0)),
        rate_limit_paced_calls=int(inference.get("rate_limit_paced_calls", 0)),
        rate_limit_paced_seconds=round(
            int(inference.get("rate_limit_paced_ms", 0)) / 1000, 1
        ),
        tool_calls=len(observations),
        tool_successes=sum(bool(item.get("success")) for item in observations),
        tool_failures=sum(not bool(item.get("success")) for item in observations),
        tool_cache_hits=sum(bool(item.get("cache_hit")) for item in observations),
        approval_pending=pending_approvals,
        repair_attempts=int((result.get("retry_counts") or {}).get("coding", 0)),
        failures=failures[-20:],
        recent_events=[event.model_dump(mode="json") for event in events[-20:]],
    )


def stage_progress(stage: str) -> float:
    return STAGE_PROGRESS.get(stage, 0.0)


def _failures(
    task: Task, events: list[TaskEvent], observations: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if task.error:
        items.append({"source": "task", "message": task.error[:500]})
    for event in events:
        if event.event_type in {"task_failed", "task_cancelled", "execution_recovered"}:
            items.append({
                "source": "lifecycle",
                "event": event.event_type,
                "message": str(event.data.get("error") or event.data.get("reason") or "")[:500],
            })
    for item in observations:
        if not item.get("success"):
            items.append({
                "source": "tool",
                "tool": item.get("tool_name"),
                "error_code": item.get("error_code"),
            })
    return items
