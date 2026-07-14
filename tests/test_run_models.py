"""Invariant tests for the rebuilt orchestrator's authoritative state."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from src.core.run_models import (
    AcceptanceCriterion,
    ActionKind,
    ActionRecord,
    ArtifactChange,
    ArtifactOperation,
    CriterionOutcome,
    CriterionStatus,
    Observation,
    PlanStep,
    RunStatus,
    TaskRun,
    TerminalDecision,
    UnresolvedRisk,
    VerificationMethod,
    WorkerType,
)


def _run() -> TaskRun:
    return TaskRun(
        repository_id="repo-123",
        base_revision="abc123",
        request="Fix the parser",
    )


def test_task_identity_survives_state_transition() -> None:
    run = _run()
    exploring = run.transition_to(RunStatus.EXPLORING)

    assert exploring.task_id == run.task_id
    assert exploring.repository_id == run.repository_id
    assert exploring.base_revision == run.base_revision
    assert exploring.status == RunStatus.EXPLORING


def test_illegal_state_transition_is_rejected() -> None:
    with pytest.raises(ValueError, match="Illegal run transition"):
        _run().transition_to(RunStatus.COMPLETED)


def test_terminal_state_cannot_transition() -> None:
    run = _run().model_copy(update={"status": RunStatus.FAILED})
    with pytest.raises(ValueError, match="Illegal run transition"):
        run.transition_to(RunStatus.EXPLORING)


def test_plan_step_cannot_depend_on_itself() -> None:
    step_id = uuid4()
    with pytest.raises(ValidationError, match="cannot depend on itself"):
        PlanStep(
            step_id=step_id,
            plan_revision=1,
            worker=WorkerType.EXPLORER,
            objective="Map the repository",
            depends_on=[step_id],
        )


def test_successful_observation_requires_zero_exit_code() -> None:
    with pytest.raises(ValidationError, match="non-zero exit code"):
        Observation(success=True, exit_code=1)


def test_timed_out_observation_cannot_succeed() -> None:
    with pytest.raises(ValidationError, match="cannot succeed"):
        Observation(success=True, timed_out=True)


def test_completed_action_requires_observation() -> None:
    with pytest.raises(ValidationError, match="must include an observation"):
        ActionRecord(
            task_id=uuid4(),
            step_id=uuid4(),
            kind=ActionKind.TOOL_CALL,
            completed_at=datetime.now(timezone.utc),
        )


def test_artifact_path_cannot_escape_repository() -> None:
    with pytest.raises(ValidationError, match="cannot traverse"):
        ArtifactChange(
            task_id=uuid4(),
            path="../secret.txt",
            operation=ArtifactOperation.CREATED,
            after_sha256="a" * 64,
            produced_by_action_id=uuid4(),
        )


def test_created_artifact_requires_after_hash() -> None:
    with pytest.raises(ValidationError, match="requires an after hash"):
        ArtifactChange(
            task_id=uuid4(),
            path="src/app.py",
            operation=ArtifactOperation.CREATED,
            produced_by_action_id=uuid4(),
        )


def test_completion_requires_verified_criteria() -> None:
    with pytest.raises(ValidationError, match="must be verified"):
        TerminalDecision(
            task_id=uuid4(),
            status=RunStatus.COMPLETED,
            reason="Implementation finished",
            criteria=[
                CriterionOutcome(
                    criterion_id=uuid4(),
                    required=True,
                    status=CriterionStatus.FAILED,
                )
            ],
        )


def test_completion_rejects_blocking_risks() -> None:
    with pytest.raises(ValidationError, match="blocking risks"):
        TerminalDecision(
            task_id=uuid4(),
            status=RunStatus.COMPLETED,
            reason="Implementation finished",
            criteria=[
                CriterionOutcome(
                    criterion_id=uuid4(),
                    required=True,
                    status=CriterionStatus.VERIFIED,
                )
            ],
            unresolved_risks=[UnresolvedRisk(description="Tests did not run")],
        )


def test_verified_completion_is_valid() -> None:
    task_id = uuid4()
    criterion = AcceptanceCriterion(
        description="Parser accepts valid input",
        verification_method=VerificationMethod.TEST,
        status=CriterionStatus.VERIFIED,
        evidence_ids=[uuid4()],
    )

    decision = TerminalDecision(
        task_id=task_id,
        status=RunStatus.COMPLETED,
        reason="All required checks passed",
        criteria=[
            CriterionOutcome(
                criterion_id=criterion.criterion_id,
                required=criterion.required,
                status=criterion.status,
                evidence_ids=criterion.evidence_ids,
            )
        ],
        evidence_ids=criterion.evidence_ids,
    )

    assert decision.status == RunStatus.COMPLETED
