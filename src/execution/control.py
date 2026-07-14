"""Persistent execution-control records for queueing and recovery."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from uuid import UUID

from pydantic import BaseModel, Field


class ExecutionState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    CANCELLATION_REQUESTED = "cancellation_requested"
    CANCELLED = "cancelled"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class ExecutionRecord(BaseModel):
    task_id: UUID
    state: ExecutionState
    attempt: int = Field(default=0, ge=0)
    resume_requested: bool = False
    current_stage: str | None = None
    progress_percent: float = Field(default=0.0, ge=0.0, le=100.0)
    worker_id: str | None = None
    queue_job_id: str | None = None
    started_at: datetime | None = None
    heartbeat_at: datetime | None = None
    finished_at: datetime | None = None
    updated_at: datetime
    last_error: str | None = None
