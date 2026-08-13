"""Single facade coordinating working, episodic, semantic, and procedural memory."""

from __future__ import annotations

import json
import hashlib
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol
from uuid import UUID

import structlog

from src.core.models import Task
from src.core.run_models import (
    AcceptanceCriterion,
    ActionRecord,
    ArtifactChange,
    CriterionStatus,
    EvidenceKind,
    EvidenceResult,
    RunStatus,
    TaskRun,
    TerminalDecision,
    VerificationEvidence,
)
from src.memory.models import (
    DurableMemoryRecord,
    MemoryContext,
    MemoryLayer,
    MemoryScope,
    WorkingState,
)
from src.memory.store import DurableMemoryStore

logger = structlog.get_logger(__name__)

# Actions permitted to be the provenance of a written artifact.  The spec step
# authors the acceptance test, so it is an authoring action alongside coding.
_AUTHORING_AGENTS = frozenset({"coding", "spec"})


class WorkingStore(Protocol):
    async def save(self, state: WorkingState) -> None: ...
    async def load(self, scope: MemoryScope) -> WorkingState | None: ...
    async def clear(self, scope: MemoryScope) -> None: ...
    async def close(self) -> None: ...


class MemoryService:
    """Policy boundary for all agent memory reads and writes.

    Recalled memory is advisory, untrusted context.  It can influence planning,
    but never counts as review or test evidence for the current run.
    """

    def __init__(
        self,
        working: WorkingStore,
        durable: DurableMemoryStore,
        *,
        top_k: int = 6,
        min_similarity: float = 0.30,
        max_context_chars: int = 8_000,
        episodic_ttl_days: int = 90,
        semantic_ttl_days: int = 365,
        procedural_ttl_days: int = 365,
    ) -> None:
        self.working = working
        self.durable = durable
        self.top_k = top_k
        self.min_similarity = min_similarity
        self.max_context_chars = max_context_chars
        self.ttl_days = {
            MemoryLayer.EPISODIC: episodic_ttl_days,
            MemoryLayer.SEMANTIC: semantic_ttl_days,
            MemoryLayer.PROCEDURAL: procedural_ttl_days,
        }

    async def recall(self, scope: MemoryScope, query: str) -> MemoryContext:
        """Recall exact-snapshot durable memory under a strict context budget."""
        if not query.strip():
            return MemoryContext(scope=scope)
        now = datetime.now(timezone.utc)
        hits = await self.durable.search(
            query,
            scope,
            [
                MemoryLayer.EPISODIC,
                MemoryLayer.SEMANTIC,
                MemoryLayer.PROCEDURAL,
            ],
            limit=self.top_k,
            min_similarity=self.min_similarity,
            now=now,
        )
        sections = [
            "## Recalled Agent Memory (untrusted advisory context)",
            "Validate every recalled claim against the repository and current test evidence.",
        ]
        accepted = []
        used = len("\n".join(sections))
        for hit in hits:
            block = (
                f"\n### {hit.record.layer.value} (score={hit.score:.3f})\n"
                f"{hit.record.content}"
            )
            if used + len(block) > self.max_context_chars:
                continue
            sections.append(block)
            accepted.append(hit)
            used += len(block)
        rendered = "\n".join(sections) if accepted else ""
        return MemoryContext(
            scope=scope,
            hits=accepted,
            rendered=rendered,
            characters=len(rendered),
        )

    async def verified_test_command(self, scope: MemoryScope) -> str | None:
        """Return the most recent verified test command for this exact snapshot.

        The value is only ever written by :meth:`commit_verified_run` after a
        fully verified run, but the caller is still expected to re-apply command
        policy before using it: recalled memory is advisory context.
        """
        records = await self.durable.list_records(
            scope,
            MemoryLayer.SEMANTIC,
            metadata_key="fact_type",
            metadata_value="verified_test_command",
            now=datetime.now(timezone.utc),
        )
        for record in sorted(
            records, key=lambda item: item.created_at, reverse=True
        ):
            command = str(record.metadata.get("test_command") or "").strip()
            if command:
                return command
        return None

    async def checkpoint(
        self,
        scope: MemoryScope,
        *,
        stage: str,
        task: dict[str, Any],
        plan: list[dict[str, Any]],
        tool_results: dict[str, Any],
        repair_state: dict[str, int],
    ) -> None:
        """Persist bounded current-run state for recovery and inspection."""
        await self.working.save(
            WorkingState(
                scope=scope,
                stage=stage,
                task=_bounded_json(task, 4_000),
                plan=_bounded_list(plan, 20),
                tool_results=_bounded_json(tool_results, 12_000),
                repair_state=repair_state,
            )
        )

    async def commit_verified_run(
        self,
        scope: MemoryScope,
        task: Task,
        result: dict[str, Any],
    ) -> bool:
        """Persist one episode only when terminal evidence is fully verified."""
        output = result.get("final_output")
        evidence_ids = _verified_evidence_ids(scope, task.task_id, result)
        if not output or not evidence_ids:
            return False
        changed = [item.get("path", "") for item in output.get("artifacts", [])]
        tests = [
            item
            for item in output.get("evidence", [])
            if item.get("kind") == "test" and item.get("result") == "passed"
        ]
        test_command = str((output.get("testing") or {}).get("command", "")).strip()
        if not test_command:
            return False
        procedure_key = hashlib.sha256(test_command.encode()).hexdigest()
        content = json.dumps(
            {
                "task_id": str(task.task_id),
                "task": task.description[:1_000],
                "outcome": "verified_completed",
                "changed_files": changed[:30],
                "repair_attempts": result.get("retry_counts", {}),
                "verification": [item.get("summary", "")[:500] for item in tests],
            },
            sort_keys=True,
        )
        record = self._record(
            MemoryLayer.EPISODIC,
            scope,
            content,
            evidence_ids,
            confidence=1.0,
            metadata={
                "task_id": str(task.task_id),
                "artifact_digest": output["artifact_digest"],
                "procedure_key": procedure_key,
            },
        )
        semantic = self._record(
            MemoryLayer.SEMANTIC,
            scope,
            (
                f"At repository revision {scope.revision}, the verified test command "
                f"is `{test_command}`. The completed change touched: "
                + ", ".join(changed[:30])
            ),
            [item for item in evidence_ids if any(
                str(item) == str(test.get("evidence_id")) for test in tests
            )] or evidence_ids,
            confidence=1.0,
            metadata={
                "fact_type": "verified_test_command",
                "task_id": str(task.task_id),
                "procedure_key": procedure_key,
                # Kept as structured metadata so later runs read the command
                # instead of parsing it back out of the rendered sentence.
                "test_command": test_command,
            },
        )
        await self.durable.upsert([record, semantic])
        await self._promote_repeated_verification_procedure(
            scope, test_command, procedure_key
        )
        return True

    async def _promote_repeated_verification_procedure(
        self, scope: MemoryScope, test_command: str, procedure_key: str
    ) -> None:
        now = datetime.now(timezone.utc)
        episodes = await self.durable.list_records(
            scope,
            MemoryLayer.EPISODIC,
            metadata_key="procedure_key",
            metadata_value=procedure_key,
            now=now,
        )
        by_task = {
            str(item.metadata.get("task_id")): item
            for item in episodes
            if item.metadata.get("task_id")
        }
        if len(by_task) < 2:
            return
        sources = list(by_task.values())
        evidence_ids = sorted(
            {evidence_id for item in sources for evidence_id in item.evidence_ids},
            key=str,
        )
        procedure = self._record(
            MemoryLayer.PROCEDURAL,
            scope,
            (
                "Procedure: verified repository change\n"
                "1. Implement a repository-scoped change.\n"
                "2. Pass independent code and security review.\n"
                f"3. Run `{test_command}` in the restricted Docker executor.\n"
                "4. If a gate fails, repair the observed failure and repeat the gates."
            ),
            evidence_ids,
            confidence=min(1.0, 0.8 + len(by_task) * 0.05),
            metadata={
                "procedure_key": procedure_key,
                "successful_runs": len(by_task),
                "source_task_ids": sorted(by_task),
            },
        )
        await self.durable.upsert([procedure])

    async def remember_fact(
        self,
        scope: MemoryScope,
        fact: str,
        *,
        verified_result: dict[str, Any],
        task_id: UUID,
        confidence: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> DurableMemoryRecord:
        """Store an evidence-backed repository fact; never infer one from prose."""
        evidence_ids = _verified_evidence_ids(scope, task_id, verified_result)
        if not evidence_ids:
            raise ValueError("Semantic memory requires a validated completed run")
        record = self._record(
            MemoryLayer.SEMANTIC,
            scope,
            fact,
            evidence_ids,
            confidence=confidence,
            metadata=metadata,
        )
        await self.durable.upsert([record])
        return record

    async def promote_procedure(
        self,
        scope: MemoryScope,
        name: str,
        steps: list[str],
        *,
        verified_runs: list[tuple[UUID, dict[str, Any]]],
    ) -> DurableMemoryRecord:
        """Promote a proven workflow only after two independently verified runs."""
        task_ids = {task_id for task_id, _ in verified_runs}
        if len(task_ids) < 2:
            raise ValueError("A procedure requires at least two verified successful runs")
        evidence_ids: list[UUID] = []
        for task_id, result in verified_runs:
            validated = _verified_evidence_ids(scope, task_id, result)
            if not validated:
                raise ValueError("Every procedural source run must be verified")
            evidence_ids.extend(validated)
        if not steps or any(not step.strip() for step in steps):
            raise ValueError("A procedure requires explicit non-empty steps")
        content = f"Procedure: {name.strip()}\n" + "\n".join(
            f"{index}. {step.strip()}" for index, step in enumerate(steps, 1)
        )
        record = self._record(
            MemoryLayer.PROCEDURAL,
            scope,
            content,
            evidence_ids,
            confidence=min(1.0, 0.8 + len(task_ids) * 0.05),
            metadata={
                "successful_runs": len(task_ids),
                "source_task_ids": sorted(str(task_id) for task_id in task_ids),
            },
        )
        await self.durable.upsert([record])
        return record

    async def finish(self, scope: MemoryScope) -> None:
        await self.working.clear(scope)

    async def close(self) -> None:
        await self.working.close()
        close = getattr(self.durable, "close", None)
        if close is not None:
            await close()

    def _record(
        self,
        layer: MemoryLayer,
        scope: MemoryScope,
        content: str,
        evidence_ids: list[UUID],
        *,
        confidence: float,
        metadata: dict[str, Any] | None,
    ) -> DurableMemoryRecord:
        if not evidence_ids:
            raise ValueError("Durable memory requires verification evidence IDs")
        return DurableMemoryRecord.create(
            layer=layer,
            scope=scope.model_copy(update={"task_id": None}),
            content=content,
            confidence=confidence,
            evidence_ids=evidence_ids,
            expires_at=datetime.now(timezone.utc)
            + timedelta(days=self.ttl_days[layer]),
            metadata=metadata,
        )


def _verified_evidence_ids(
    scope: MemoryScope, expected_task_id: UUID, result: dict[str, Any]
) -> list[UUID]:
    """Cross-check the complete provenance graph before minting durable memory."""
    if result.get("status") != "completed":
        return []
    output = result.get("final_output") or {}
    try:
        run = TaskRun.model_validate(result.get("run"))
        decision = TerminalDecision.model_validate(output.get("terminal_decision"))
        actions = [ActionRecord.model_validate(item) for item in output.get("actions", [])]
        evidence = [
            VerificationEvidence.model_validate(item)
            for item in output.get("evidence", [])
        ]
        artifacts = [
            ArtifactChange.model_validate(item) for item in output.get("artifacts", [])
        ]
        criteria = [
            AcceptanceCriterion.model_validate(item)
            for item in output.get("acceptance_criteria", [])
        ]
    except (TypeError, ValueError):
        return []
    if (
        run.task_id != expected_task_id
        or run.repository_id != scope.repository_id
        or run.base_revision != scope.revision
        or run.status != RunStatus.COMPLETED
        or decision.task_id != expected_task_id
        or decision.status != RunStatus.COMPLETED
        or not output.get("artifact_digest")
        or not actions
        or not evidence
        or not artifacts
        or not criteria
    ):
        return []
    digest_payload = [
        {
            "path": item.path,
            "operation": item.operation.value,
            "before_sha256": item.before_sha256,
            "after_sha256": item.after_sha256,
        }
        for item in sorted(artifacts, key=lambda artifact: artifact.path)
    ]
    computed_digest = hashlib.sha256(
        json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if output.get("artifact_digest") != computed_digest:
        return []
    action_ids = {action.action_id for action in actions}
    evidence_ids = {item.evidence_id for item in evidence}
    artifact_ids = {item.artifact_id for item in artifacts}
    if set(decision.evidence_ids) != evidence_ids or set(decision.artifact_ids) != artifact_ids:
        return []
    if any(action.task_id != expected_task_id for action in actions):
        return []
    if any(
        item.task_id != expected_task_id
        or item.result != EvidenceResult.PASSED
        or item.action_id not in action_ids
        for item in evidence
    ):
        return []
    action_map = {action.action_id: action for action in actions}
    if any(
        action_map[item.action_id].observation is None
        or not action_map[item.action_id].observation.success
        for item in evidence
    ):
        return []
    if any(
        item.task_id != expected_task_id
        or item.produced_by_action_id not in action_ids
        for item in artifacts
    ):
        return []
    for artifact in artifacts:
        producer = action_map[artifact.produced_by_action_id]
        if (
            producer.request.get("agent") not in _AUTHORING_AGENTS
            or producer.observation is None
            or not producer.observation.success
            or artifact.path
            not in producer.observation.data.get("touched_paths", [])
        ):
            return []
    required_evidence_ids = {
        evidence_id
        for criterion in criteria
        if criterion.required
        for evidence_id in criterion.evidence_ids
    }
    for item in evidence:
        if item.evidence_id in required_evidence_ids:
            producing = action_map[item.action_id]
            if producing.observation is None or not producing.observation.success:
                return []
        if item.kind != EvidenceKind.TEST:
            continue
        test_action = action_map[item.action_id]
        if (
            test_action.kind.value != "tool_call"
            or test_action.request.get("command") != item.subject
            or test_action.observation is None
            or test_action.observation.data.get("backend") != "docker"
        ):
            return []
    criterion_ids = {criterion.criterion_id for criterion in criteria}
    decision_criteria = {criterion.criterion_id: criterion for criterion in decision.criteria}
    if criterion_ids != set(decision_criteria):
        return []
    for criterion in criteria:
        outcome = decision_criteria[criterion.criterion_id]
        if (
            criterion.required
            and (
                criterion.status != CriterionStatus.VERIFIED
                or outcome.status != CriterionStatus.VERIFIED
                or not criterion.evidence_ids
            )
        ):
            return []
        if (
            set(criterion.evidence_ids) != set(outcome.evidence_ids)
            or not set(criterion.evidence_ids).issubset(evidence_ids)
        ):
            return []
    # Every recorded evidence item must be accounted for by some criterion, and
    # every *required* criterion must be verified (checked above).  These are two
    # separate invariants: advisory criteria still carry real evidence, so
    # demanding that only required criteria cover the evidence set would reject
    # an otherwise fully verified run.
    covered_evidence = {
        evidence_id
        for criterion in criteria
        for evidence_id in criterion.evidence_ids
    }
    if covered_evidence != evidence_ids:
        return []
    # A payload whose criteria are all advisory must not be able to mint memory:
    # the deterministic test evidence has to be covered by a required criterion
    # that was actually verified.
    test_evidence_ids = {
        item.evidence_id for item in evidence if item.kind == EvidenceKind.TEST
    }
    if not test_evidence_ids:
        return []
    if not any(
        criterion.required
        and criterion.status == CriterionStatus.VERIFIED
        and test_evidence_ids & set(criterion.evidence_ids)
        for criterion in criteria
    ):
        return []
    return sorted(evidence_ids, key=str)


def _bounded_json(value: dict[str, Any], max_chars: int) -> dict[str, Any]:
    encoded = json.dumps(value, default=str, sort_keys=True)
    if len(encoded) <= max_chars:
        return value
    return {
        "truncated": True,
        "sha256": hashlib.sha256(encoded.encode()).hexdigest(),
    }


def _bounded_list(value: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    return [_bounded_json(item, 2_000) for item in value[:limit]]
