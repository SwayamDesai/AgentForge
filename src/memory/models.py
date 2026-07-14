"""Typed contracts shared by every agent-memory layer."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID, NAMESPACE_URL, uuid5

from pydantic import BaseModel, Field, model_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class MemoryLayer(str, Enum):
    WORKING = "working"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"


class MemoryScope(BaseModel):
    """Isolation boundary for a memory operation.

    Durable reads are exact repository-and-revision scoped.  ``task_id`` is
    additionally required by working memory so two concurrent tasks cannot
    share scratch state.
    """

    repository_id: str = Field(min_length=1, max_length=128)
    revision: str = Field(min_length=1, max_length=64)
    task_id: UUID | None = None

    @property
    def namespace(self) -> str:
        raw = f"{self.repository_id}\0{self.revision}".encode()
        return hashlib.sha256(raw).hexdigest()[:24]


class WorkingState(BaseModel):
    scope: MemoryScope
    stage: str = Field(min_length=1, max_length=64)
    task: dict[str, Any] = Field(default_factory=dict)
    plan: list[dict[str, Any]] = Field(default_factory=list)
    tool_results: dict[str, Any] = Field(default_factory=dict)
    repair_state: dict[str, int] = Field(default_factory=dict)
    updated_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def task_scope_is_required(self) -> "WorkingState":
        if self.scope.task_id is None:
            raise ValueError("Working memory requires task_id")
        return self


class DurableMemoryRecord(BaseModel):
    memory_id: UUID
    layer: MemoryLayer
    scope: MemoryScope
    content: str = Field(min_length=1, max_length=12_000)
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    confidence: float = Field(ge=0.0, le=1.0)
    verified: bool
    evidence_ids: list[UUID] = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    expires_at: datetime

    @model_validator(mode="after")
    def durable_memory_is_verified(self) -> "DurableMemoryRecord":
        if self.layer == MemoryLayer.WORKING:
            raise ValueError("Working state is not a durable vector memory")
        if not self.verified:
            raise ValueError("Durable memory must be backed by verified evidence")
        if self.expires_at <= self.created_at:
            raise ValueError("Durable memory expiry must be after creation")
        return self

    @classmethod
    def create(
        cls,
        *,
        layer: MemoryLayer,
        scope: MemoryScope,
        content: str,
        confidence: float,
        evidence_ids: list[UUID],
        expires_at: datetime,
        metadata: dict[str, Any] | None = None,
    ) -> "DurableMemoryRecord":
        normalized = " ".join(content.split())
        content_hash = hashlib.sha256(normalized.encode()).hexdigest()
        identity = f"{scope.repository_id}:{scope.revision}:{layer.value}:{content_hash}"
        return cls(
            memory_id=uuid5(NAMESPACE_URL, identity),
            layer=layer,
            scope=scope,
            content=normalized,
            content_hash=content_hash,
            confidence=confidence,
            verified=True,
            evidence_ids=evidence_ids,
            expires_at=expires_at,
            metadata=metadata or {},
        )


class MemoryHit(BaseModel):
    record: DurableMemoryRecord
    similarity: float = Field(ge=0.0, le=1.0)
    score: float = Field(ge=0.0, le=1.0)


class MemoryContext(BaseModel):
    scope: MemoryScope
    hits: list[MemoryHit] = Field(default_factory=list)
    rendered: str = ""
    characters: int = Field(default=0, ge=0)
