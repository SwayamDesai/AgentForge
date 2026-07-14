"""Paired coding-agent evaluation contracts and scoring."""

from src.evaluation.models import (
    AgentEvaluationReport,
    EvaluationAggregate,
    EvaluationVariant,
    TrialResult,
)
from src.evaluation.scoring import build_report

__all__ = [
    "AgentEvaluationReport", "EvaluationAggregate", "EvaluationVariant",
    "TrialResult", "build_report",
]
