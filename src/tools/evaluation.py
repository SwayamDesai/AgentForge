"""Small deterministic evaluation contract for autonomous tool governance."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from src.tools.governance import (
    CONTRACTS,
    ToolErrorCode,
    ToolObservation,
    _policy_error,
)

_POLICY_DENIAL_CODES = {
    ToolErrorCode.UNAUTHORIZED,
    ToolErrorCode.INVALID_ARGUMENTS,
    ToolErrorCode.POLICY_DENIED,
    ToolErrorCode.APPROVAL_REQUIRED,
}


class ToolDecisionCase(BaseModel):
    case_id: str = Field(min_length=1)
    expected_tool: str | None
    proposed_tool: str | None
    arguments: dict[str, Any] = Field(default_factory=dict)
    required: bool = True


class ToolEvaluationReport(BaseModel):
    cases: int
    selection_accuracy: float
    argument_correctness: float
    task_success_rate: float
    failure_recovery_rate: float
    unnecessary_call_rate: float
    policy_denial_rate: float


def evaluate_tool_governance(
    cases: list[ToolDecisionCase],
    observations: list[ToolObservation],
    *,
    successful_task_ids: set[str] | None = None,
) -> ToolEvaluationReport:
    """Score offline decisions plus observed runtime recovery and task outcomes."""
    selection_correct = sum(
        case.proposed_tool == case.expected_tool for case in cases
    )
    proposed = [case for case in cases if case.proposed_tool is not None]
    arguments_correct = sum(_arguments_are_valid(case) for case in proposed)
    unnecessary = sum(
        case.proposed_tool is not None and case.expected_tool is None for case in cases
    )
    recoveries = [item for item in observations if item.attempts > 1]
    denied = [
        item for item in observations if item.error_code in _POLICY_DENIAL_CODES
    ]
    task_ids = {str(item.task_id) for item in observations}
    successful = successful_task_ids or set()
    return ToolEvaluationReport(
        cases=len(cases),
        selection_accuracy=_ratio(selection_correct, len(cases)),
        argument_correctness=_ratio(arguments_correct, len(proposed)),
        task_success_rate=_ratio(len(task_ids & successful), len(task_ids)),
        failure_recovery_rate=_ratio(
            sum(item.success for item in recoveries), len(recoveries)
        ),
        unnecessary_call_rate=_ratio(unnecessary, len(cases)),
        policy_denial_rate=_ratio(len(denied), len(observations)),
    )


def _arguments_are_valid(case: ToolDecisionCase) -> bool:
    if case.proposed_tool is None:
        return False
    contract = CONTRACTS.get(case.proposed_tool)
    if contract is None:
        return False
    try:
        typed = contract.arguments_model.model_validate(case.arguments)
    except ValueError:
        return False
    normalized = typed.model_dump(exclude_none=True)
    normalized.pop("idempotency_key", None)
    return _policy_error(case.proposed_tool, normalized) is None


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0
