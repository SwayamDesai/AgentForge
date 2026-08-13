"""Versioned domain models for trustworthy agent runs.

These models are the contract for the rebuilt orchestrator.  They deliberately
separate a requested action from the observation produced by the environment,
and make completion a validated decision rather than a convenient status flag.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, model_validator


SCHEMA_VERSION = 1


def _now() -> datetime:
    return datetime.now(timezone.utc)


class RunStatus(str, Enum):
    INTAKE = "intake"
    EXPLORING = "exploring"
    PLANNING = "planning"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    REVIEWING = "reviewing"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    FAILED = "failed"


TERMINAL_RUN_STATUSES = frozenset(
    {RunStatus.COMPLETED, RunStatus.BLOCKED, RunStatus.FAILED}
)


_ALLOWED_TRANSITIONS: dict[RunStatus, frozenset[RunStatus]] = {
    RunStatus.INTAKE: frozenset({RunStatus.EXPLORING, RunStatus.BLOCKED, RunStatus.FAILED}),
    RunStatus.EXPLORING: frozenset({RunStatus.PLANNING, RunStatus.BLOCKED, RunStatus.FAILED}),
    RunStatus.PLANNING: frozenset({RunStatus.EXECUTING, RunStatus.BLOCKED, RunStatus.FAILED}),
    RunStatus.EXECUTING: frozenset(
        {
            RunStatus.PLANNING,
            RunStatus.REVIEWING,
            RunStatus.VERIFYING,
            RunStatus.BLOCKED,
            RunStatus.FAILED,
        }
    ),
    RunStatus.VERIFYING: frozenset(
        {
            RunStatus.PLANNING,
            RunStatus.EXECUTING,
            RunStatus.REVIEWING,
            RunStatus.COMPLETED,
            RunStatus.BLOCKED,
            RunStatus.FAILED,
        }
    ),
    RunStatus.REVIEWING: frozenset(
        {
            RunStatus.PLANNING,
            RunStatus.EXECUTING,
            RunStatus.VERIFYING,
            RunStatus.COMPLETED,
            RunStatus.BLOCKED,
            RunStatus.FAILED,
        }
    ),
    RunStatus.COMPLETED: frozenset(),
    RunStatus.BLOCKED: frozenset(),
    RunStatus.FAILED: frozenset(),
}


class CriterionStatus(str, Enum):
    UNVERIFIED = "unverified"
    VERIFIED = "verified"
    FAILED = "failed"
    UNKNOWN = "unknown"


class VerificationMethod(str, Enum):
    TEST = "test"
    COMMAND = "command"
    ARTIFACT = "artifact"
    REVIEW = "review"
    USER_APPROVAL = "user_approval"


class PlanStepStatus(str, Enum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    BLOCKED = "blocked"


class WorkerType(str, Enum):
    EXPLORER = "explorer"
    SPEC = "spec"
    IMPLEMENTER = "implementer"
    STATIC_CHECKER = "static_checker"
    TESTER = "tester"
    REVIEWER = "reviewer"
    SECURITY = "security"
    VERIFIER = "verifier"


class ActionKind(str, Enum):
    TOOL_CALL = "tool_call"
    MODEL_CALL = "model_call"
    APPROVAL_REQUEST = "approval_request"
    STATE_TRANSITION = "state_transition"


class ArtifactOperation(str, Enum):
    CREATED = "created"
    MODIFIED = "modified"
    MOVED = "moved"
    DELETED = "deleted"


class EvidenceKind(str, Enum):
    TEST = "test"
    SPEC = "spec"
    LINT = "lint"
    TYPECHECK = "typecheck"
    SECURITY = "security"
    ARTIFACT = "artifact"
    REVIEW = "review"


class EvidenceResult(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    UNKNOWN = "unknown"


class RunBudgets(BaseModel):
    deadline_seconds: int = Field(default=900, ge=1)
    model_calls: int = Field(default=30, ge=0)
    tool_calls: int = Field(default=100, ge=0)
    repair_attempts: int = Field(default=3, ge=0)


class TaskRun(BaseModel):
    schema_version: int = SCHEMA_VERSION
    task_id: UUID = Field(default_factory=uuid4)
    repository_id: str = Field(min_length=1)
    base_revision: str = Field(min_length=1)
    request: str = Field(min_length=1)
    status: RunStatus = RunStatus.INTAKE
    current_plan_revision: int = Field(default=0, ge=0)
    budgets: RunBudgets = Field(default_factory=RunBudgets)
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    def transition_to(self, target: RunStatus) -> "TaskRun":
        """Return a new run state if *target* is a legal transition."""
        if target not in _ALLOWED_TRANSITIONS[self.status]:
            raise ValueError(f"Illegal run transition: {self.status.value} -> {target.value}")
        return self.model_copy(update={"status": target, "updated_at": _now()})


class AcceptanceCriterion(BaseModel):
    criterion_id: UUID = Field(default_factory=uuid4)
    description: str = Field(min_length=1)
    required: bool = True
    verification_method: VerificationMethod
    status: CriterionStatus = CriterionStatus.UNVERIFIED
    evidence_ids: list[UUID] = Field(default_factory=list)


class PlanStep(BaseModel):
    step_id: UUID = Field(default_factory=uuid4)
    plan_revision: int = Field(ge=1)
    worker: WorkerType
    objective: str = Field(min_length=1)
    depends_on: list[UUID] = Field(default_factory=list)
    required_capabilities: list[str] = Field(default_factory=list)
    status: PlanStepStatus = PlanStepStatus.PENDING
    attempt: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def cannot_depend_on_itself(self) -> "PlanStep":
        if self.step_id in self.depends_on:
            raise ValueError("A plan step cannot depend on itself")
        return self


class Observation(BaseModel):
    success: bool
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    duration_ms: int = Field(default=0, ge=0)
    timed_out: bool = False
    policy_violations: list[str] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def success_must_match_process_evidence(self) -> "Observation":
        if self.success and (self.timed_out or self.policy_violations):
            raise ValueError("A timed-out or policy-violating observation cannot succeed")
        if self.success and self.exit_code not in (None, 0):
            raise ValueError("A successful observation cannot have a non-zero exit code")
        return self


class ActionRecord(BaseModel):
    action_id: UUID = Field(default_factory=uuid4)
    task_id: UUID
    step_id: UUID
    kind: ActionKind
    request: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime = Field(default_factory=_now)
    completed_at: datetime | None = None
    observation: Observation | None = None

    @model_validator(mode="after")
    def completed_action_has_observation(self) -> "ActionRecord":
        if self.completed_at is not None and self.observation is None:
            raise ValueError("A completed action must include an observation")
        return self


class ArtifactChange(BaseModel):
    artifact_id: UUID = Field(default_factory=uuid4)
    task_id: UUID
    path: str = Field(min_length=1)
    operation: ArtifactOperation
    before_sha256: str | None = None
    after_sha256: str | None = None
    produced_by_action_id: UUID

    @model_validator(mode="after")
    def hashes_match_operation(self) -> "ArtifactChange":
        if self.path.startswith("/") or ".." in self.path.split("/"):
            raise ValueError("Artifact paths must be repository-relative and cannot traverse")
        if self.operation == ArtifactOperation.CREATED and self.after_sha256 is None:
            raise ValueError("A created artifact requires an after hash")
        if self.operation == ArtifactOperation.DELETED and self.before_sha256 is None:
            raise ValueError("A deleted artifact requires a before hash")
        if self.operation == ArtifactOperation.MODIFIED and (
            self.before_sha256 is None or self.after_sha256 is None
        ):
            raise ValueError("A modified artifact requires before and after hashes")
        return self


class VerificationEvidence(BaseModel):
    evidence_id: UUID = Field(default_factory=uuid4)
    task_id: UUID
    kind: EvidenceKind
    subject: str = Field(min_length=1)
    result: EvidenceResult
    action_id: UUID
    summary: str = Field(min_length=1)


class CriterionOutcome(BaseModel):
    criterion_id: UUID
    required: bool
    status: CriterionStatus
    evidence_ids: list[UUID] = Field(default_factory=list)


class UnresolvedRisk(BaseModel):
    description: str = Field(min_length=1)
    blocking: bool = True


class TerminalDecision(BaseModel):
    task_id: UUID
    status: RunStatus
    reason: str = Field(min_length=1)
    criteria: list[CriterionOutcome]
    unresolved_risks: list[UnresolvedRisk] = Field(default_factory=list)
    artifact_ids: list[UUID] = Field(default_factory=list)
    evidence_ids: list[UUID] = Field(default_factory=list)

    @model_validator(mode="after")
    def enforce_truthful_completion(self) -> "TerminalDecision":
        if self.status not in TERMINAL_RUN_STATUSES:
            raise ValueError("A terminal decision requires a terminal status")
        if self.status == RunStatus.COMPLETED:
            required = [criterion for criterion in self.criteria if criterion.required]
            if not required:
                raise ValueError("Completion requires at least one required criterion")
            if any(criterion.status != CriterionStatus.VERIFIED for criterion in required):
                raise ValueError("Every required criterion must be verified before completion")
            if any(risk.blocking for risk in self.unresolved_risks):
                raise ValueError("Completion cannot contain unresolved blocking risks")
        return self
