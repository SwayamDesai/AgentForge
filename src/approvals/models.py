"""Typed approval records. Tokens are deliberately absent from API models."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    CONSUMED = "consumed"
    EXPIRED = "expired"


class ApprovalRequest(BaseModel):
    request_id: UUID
    task_id: UUID
    actor: str
    tool_name: str
    argument_names: list[str]
    argument_summary: dict[str, Any]
    args_hash: str
    status: ApprovalStatus
    created_at: datetime
    expires_at: datetime
    decided_at: datetime | None = None
    decided_by: str | None = None


class ApprovalDecision(BaseModel):
    approve: bool
    decided_by: str = Field(min_length=1, max_length=128)
