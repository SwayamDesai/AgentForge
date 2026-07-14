"""Deterministic aggregation for paired evaluation results."""

from __future__ import annotations

from statistics import mean

from src.evaluation.models import (
    AgentEvaluationReport,
    EvaluationAggregate,
    EvaluationVariant,
    TrialResult,
)


def build_report(
    trials: list[TrialResult], *, suite_name: str, git_commit: str,
    config_fingerprint: str, model_routes: dict[str, list[str]],
) -> AgentEvaluationReport:
    grouped = {
        variant: [item for item in trials if item.variant == variant]
        for variant in EvaluationVariant
    }
    identities = [(item.task_id, item.variant) for item in trials]
    if len(identities) != len(set(identities)):
        raise ValueError("Paired evaluation requires exactly one trial per task and variant")
    task_sets = [{item.task_id for item in items} for items in grouped.values()]
    if (
        not task_sets[0] or task_sets[0] != task_sets[1]
        or any(len(items) != len(task_sets[0]) for items in grouped.values())
    ):
        raise ValueError("Paired evaluation requires identical non-empty task IDs")
    aggregates = {variant: _aggregate(items, variant) for variant, items in grouped.items()}
    return AgentEvaluationReport(
        suite_name=suite_name,
        git_commit=git_commit,
        config_fingerprint=config_fingerprint,
        model_routes=model_routes,
        task_ids=sorted(task_sets[0]),
        aggregates=aggregates,
        paired_success_delta=round(
            aggregates[EvaluationVariant.MULTI_AGENT].task_success_rate
            - aggregates[EvaluationVariant.SINGLE_AGENT].task_success_rate,
            6,
        ),
        trials=trials,
        notes=[
            "A smoke suite validates evaluation plumbing; it is not a performance claim.",
            "Provider failures remain in the denominator.",
        ],
    )


def _aggregate(items: list[TrialResult], variant: EvaluationVariant) -> EvaluationAggregate:
    total = len(items)
    artifact_successes = sum(item.verified_success for item in items)
    successes = sum(item.end_to_end_success for item in items)
    repaired = [item for item in items if item.repair_attempts > 0]
    latencies = sorted(item.latency_ms for item in items)
    tokens = sum(item.consumed_tokens for item in items)
    tool_calls = sum(item.tool_metrics.calls for item in items)
    tool_successes = sum(item.tool_metrics.successes for item in items)
    repair_rate = _ratio(len(repaired), total) if variant == EvaluationVariant.MULTI_AGENT else None
    recovery_rate = (
        _ratio(sum(item.end_to_end_success for item in repaired), len(repaired))
        if variant == EvaluationVariant.MULTI_AGENT and repaired else None
    )
    return EvaluationAggregate(
        variant=variant,
        trials=total,
        successes=successes,
        task_success_rate=_ratio(successes, total),
        artifact_successes=artifact_successes,
        artifact_pass_rate=_ratio(artifact_successes, total),
        lifecycle_completion_rate=_ratio(
            sum(item.lifecycle_status == "completed" for item in items), total
        ),
        end_to_end_success_rate=_ratio(
            sum(item.end_to_end_success for item in items), total
        ),
        unclaimed_verified_artifact_rate=_ratio(
            sum(
                item.lifecycle_status != "completed" and item.verified_success
                for item in items
            ),
            total,
        ),
        attempted_repair_rate=repair_rate,
        repair_recovery_rate=recovery_rate,
        false_completion_rate=_ratio(sum(item.false_completion for item in items), total),
        mean_latency_ms=round(mean(latencies), 2) if latencies else 0.0,
        p50_latency_ms=_percentile(latencies, 0.50),
        p95_latency_ms=_percentile(latencies, 0.95),
        total_consumed_tokens=tokens,
        mean_consumed_tokens=round(tokens / total, 2) if total else 0.0,
        total_cost_usd=round(sum(item.cost_usd for item in items), 8),
        model_calls=sum(item.model_calls for item in items),
        tool_calls=tool_calls,
        tool_success_rate=_ratio(tool_successes, tool_calls),
        policy_denials=sum(item.tool_metrics.denials for item in items),
        tool_retried_calls=sum(item.tool_metrics.retried_calls for item in items),
        transient_model_retries=sum(item.transient_model_retries for item in items),
        provider_fallbacks=sum(item.provider_fallbacks for item in items),
        rate_limit_retries=sum(item.rate_limit_retries for item in items),
        rate_limit_exhaustions=sum(item.rate_limit_exhausted for item in items),
    )


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def _percentile(values: list[int], quantile: float) -> float:
    if not values:
        return 0.0
    index = max(0, min(len(values) - 1, round((len(values) - 1) * quantile)))
    return float(values[index])
