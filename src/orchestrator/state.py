"""LangGraph state definition for the multi-agent orchestrator."""

from __future__ import annotations

from typing import Annotated, Any, Optional, TypedDict


def _merge_results(a: dict, b: dict) -> dict:
    """Reducer: merge two agent-results dicts so parallel nodes don't overwrite each other."""
    return {**a, **b}


class OrchestratorState(TypedDict, total=False):
    """Typed state threaded through every LangGraph node.

    ``total=False`` makes all keys optional so partial updates work
    correctly — each node only needs to return the keys it changed.

    ``agent_results`` uses a custom reducer (_merge_results) so the
    review, security, and test nodes can each write their own key in
    parallel without clobbering each other.
    """

    # The task is stored as a plain JSON-serializable dict so LangGraph's
    # MemorySaver can checkpoint it without Pydantic serialization issues.
    # Reconstruct with Task(**state["task_data"]) inside nodes.
    task_data: dict[str, Any]
    original_task_data: dict[str, Any]
    run_data: dict[str, Any]

    plan: list[dict[str, Any]]
    agent_results: Annotated[dict[str, Any], _merge_results]
    baseline_snapshot: dict[str, str]
    changed_files: list[dict[str, Any]]
    verification_evidence: list[dict[str, Any]]
    action_records: list[dict[str, Any]]
    acceptance_criteria: list[dict[str, Any]]
    # Acceptance test authored before the change, plus the localizer shortlist
    # that seeds the implementer's context.
    spec: dict[str, Any]
    localization: dict[str, Any]
    # Bounded implementer conversation carried across repair attempts, plus the
    # feedback that opened the current attempt.
    # Set when an attempt produced nothing; cleared by a successful attempt.
    coding_failed: str
    coding_conversation: list[dict[str, Any]]
    coding_feedback: str
    # Structural blast-radius classification plus the human-gate outcome.
    risk_tier: str
    review_skipped: bool
    risk_reasons: list[str]
    human_gate: dict[str, Any]
    artifact_digest: Optional[str]
    retry_counts: dict[str, int]
    # One entry per failed gate: {"gate", "attempt", "digest", "signature"}.
    # Used to stop a repair loop that keeps producing the identical failure.
    progress_history: list[dict[str, Any]]
    status: str
    error: Optional[str]
    final_output: Optional[dict[str, Any]]
