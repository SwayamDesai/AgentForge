"""Typed evidence returned by an execution backend."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CommandExecutionResult(BaseModel):
    """Auditable result of one isolated command invocation."""

    success: bool
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_ms: int = Field(ge=0)
    error: str | None = None
    truncated: bool = False
    backend: str = "docker"
    container_id: str | None = None
    image: str
    image_id: str | None = None
