"""Immutable result schema for paired agent evaluations."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class EvaluationVariant(str, Enum):
    MULTI_AGENT = "multi_agent"
    SINGLE_AGENT = "single_agent"


class FailureCategory(str, Enum):
    NONE = "none"
    VERIFICATION_FAILED = "verification_failed"
    MODEL_RATE_LIMIT = "model_rate_limit"
    MODEL_ERROR = "model_error"
    TOOL_ERROR = "tool_error"
    TIMEOUT = "timeout"
    POLICY_DENIED = "policy_denied"
    INTERNAL_ERROR = "internal_error"
    LIFECYCLE_BLOCKED = "lifecycle_blocked"
    LIFECYCLE_FAILED = "lifecycle_failed"


class ToolMetrics(BaseModel):
    calls: int = 0
    successes: int = 0
    denials: int = 0
    retried_calls: int = 0


class TrialResult(BaseModel):
    task_id: str = Field(min_length=1)
    variant: EvaluationVariant
    verified_success: bool
    subject_claimed_completion: bool = False
    lifecycle_status: Literal["completed", "blocked", "failed"]
    lifecycle_error: str | None = None
    failure_category: FailureCategory = FailureCategory.NONE
    error_type: str | None = None
    latency_ms: int = Field(ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    consumed_tokens: int = Field(default=0, ge=0)
    model_calls: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    repair_attempts: int = Field(default=0, ge=0)
    tool_metrics: ToolMetrics = Field(default_factory=ToolMetrics)
    transient_model_retries: int = Field(default=0, ge=0)
    provider_fallbacks: int = Field(default=0, ge=0)
    rate_limit_retries: int = Field(default=0, ge=0)
    rate_limit_exhausted: bool = False
    verification: dict[str, Any] = Field(default_factory=dict)

    @property
    def false_completion(self) -> bool:
        return self.subject_claimed_completion and not self.verified_success

    @property
    def end_to_end_success(self) -> bool:
        """The lifecycle and independent verification must both succeed."""
        return self.lifecycle_status == "completed" and self.verified_success


class EvaluationAggregate(BaseModel):
    variant: EvaluationVariant
    trials: int
    successes: int
    task_success_rate: float
    artifact_successes: int
    artifact_pass_rate: float
    lifecycle_completion_rate: float
    end_to_end_success_rate: float
    unclaimed_verified_artifact_rate: float
    attempted_repair_rate: float | None
    repair_recovery_rate: float | None
    false_completion_rate: float
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_consumed_tokens: int
    mean_consumed_tokens: float
    total_cost_usd: float
    model_calls: int
    tool_calls: int
    tool_success_rate: float
    policy_denials: int
    tool_retried_calls: int
    transient_model_retries: int
    provider_fallbacks: int
    rate_limit_retries: int
    rate_limit_exhaustions: int


class AgentEvaluationReport(BaseModel):
    schema_version: int = 2
    suite_name: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    git_commit: str
    config_fingerprint: str
    model_routes: dict[str, list[str]]
    task_ids: list[str]
    aggregates: dict[EvaluationVariant, EvaluationAggregate]
    paired_success_delta: float
    trials: list[TrialResult]
    notes: list[str] = Field(default_factory=list)
