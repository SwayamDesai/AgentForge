"""Core domain models for the multi-agent coding system."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class TaskStatus(str, Enum):
    PENDING = "pending"
    PLANNING = "planning"
    EXECUTING = "executing"
    REVIEWING = "reviewing"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"


class AgentType(str, Enum):
    ORCHESTRATOR = "orchestrator"
    CODING = "coding"
    REVIEW = "review"
    SECURITY = "security"
    TESTING = "testing"
    DOCUMENTATION = "documentation"


class Severity(str, Enum):
    BLOCKER = "blocker"
    MAJOR = "major"
    MINOR = "minor"
    NIT = "nit"


class Task(BaseModel):
    task_id: UUID = Field(default_factory=uuid4)
    title: str
    description: str
    status: TaskStatus = TaskStatus.PENDING
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: Optional[datetime] = None
    parent_task_id: Optional[UUID] = None
    subtasks: list[UUID] = Field(default_factory=list)
    assigned_agent: Optional[AgentType] = None
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    retry_count: int = 0
    max_retries: int = 3
    metadata: dict[str, Any] = Field(default_factory=dict)


class CodeOutput(BaseModel):
    language: str
    file_path: str
    code: str
    explanation: str


class ReviewComment(BaseModel):
    file_path: str
    line_number: Optional[int] = None
    severity: Severity
    comment: str
    suggestion: Optional[str] = None


class ReviewResult(BaseModel):
    approved: bool
    comments: list[ReviewComment]
    summary: str


class SecurityFinding(BaseModel):
    finding_type: str
    severity: Severity
    file_path: str
    line_number: Optional[int] = None
    description: str
    recommendation: str
    cvss_score: Optional[float] = None


class SecurityReport(BaseModel):
    passed: bool
    findings: list[SecurityFinding]
    summary: str


class ToolCall(BaseModel):
    tool_name: str
    arguments: dict[str, Any]


class ToolResult(BaseModel):
    tool_name: str
    success: bool
    output: Any
    error: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RAGContext(BaseModel):
    chunks: list[str]
    sources: list[str]
    scores: list[float]
    hits: list["RetrievalHit"] = Field(default_factory=list)
    diagnostics: "RetrievalDiagnostics | None" = None


class RetrievalHit(BaseModel):
    repository_id: str
    revision: str
    generation: str
    file_path: str
    text: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    symbol: str | None = None
    node_type: str | None = None
    chunk_strategy: str
    rank: int = Field(ge=1)
    dense_rank: int | None = None
    sparse_rank: int | None = None
    dense_score: float | None = None
    sparse_score: float | None = None
    fused_score: float = 0.0
    rerank_score: float = 0.0


class RetrievalDiagnostics(BaseModel):
    strategy: str
    chunking_strategy: str = "line"
    candidate_count: int = Field(ge=0)
    returned_count: int = Field(ge=0)
    cache_hit: bool = False
    dense_latency_ms: float = Field(default=0.0, ge=0)
    sparse_latency_ms: float = Field(default=0.0, ge=0)
    rerank_latency_ms: float = Field(default=0.0, ge=0)
    total_latency_ms: float = Field(default=0.0, ge=0)
    errors: list[str] = Field(default_factory=list)


class LLMResponse(BaseModel):
    """Unified response from any LLM backend."""

    content: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    model: str
    usage: dict[str, Any] = Field(default_factory=dict)
    cost_usd: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class TaskEvent(BaseModel):
    """Append-only event for event sourcing — every state change is recorded."""

    event_id: UUID = Field(default_factory=uuid4)
    task_id: UUID
    event_type: str
    agent_type: Optional[AgentType] = None
    data: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
