"""Trust, isolation, and lifecycle tests for the four-layer memory system."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest

from src.core.models import Task
from src.core.run_models import (
    AcceptanceCriterion,
    ActionKind,
    ActionRecord,
    ArtifactChange,
    ArtifactOperation,
    CriterionOutcome,
    CriterionStatus,
    EvidenceKind,
    EvidenceResult,
    Observation,
    RunStatus,
    TaskRun,
    TerminalDecision,
    VerificationEvidence,
    VerificationMethod,
)
from src.memory.models import (
    DurableMemoryRecord,
    MemoryLayer,
    MemoryScope,
    WorkingState,
)
from src.memory.service import MemoryService
from src.memory.store import InMemoryMemoryStore, QdrantMemoryStore
from src.memory.working import InMemoryWorkingMemory
from src.memory.working import WorkingMemory


def _service(**kwargs: object) -> tuple[MemoryService, InMemoryWorkingMemory, InMemoryMemoryStore]:
    working = InMemoryWorkingMemory()
    durable = InMemoryMemoryStore()
    return MemoryService(working, durable, **kwargs), working, durable


def _verified_result(scope: MemoryScope, task_id: UUID, command: str = "pytest -q") -> dict:
    step_ids = [uuid4() for _ in range(4)]
    coding = ActionRecord(
        task_id=task_id,
        step_id=step_ids[0],
        kind=ActionKind.MODEL_CALL,
        request={"agent": "coding", "attempt": 1},
        completed_at=datetime.now(timezone.utc),
        observation=Observation(
            success=True,
            data={"touched_paths": ["solution.py"]},
        ),
    )
    review = ActionRecord(
        task_id=task_id,
        step_id=step_ids[1],
        kind=ActionKind.MODEL_CALL,
        request={"agent": "review"},
        completed_at=datetime.now(timezone.utc),
        observation=Observation(success=True),
    )
    security = ActionRecord(
        task_id=task_id,
        step_id=step_ids[2],
        kind=ActionKind.MODEL_CALL,
        request={"agent": "security"},
        completed_at=datetime.now(timezone.utc),
        observation=Observation(success=True),
    )
    testing = ActionRecord(
        task_id=task_id,
        step_id=step_ids[3],
        kind=ActionKind.TOOL_CALL,
        request={"command": command},
        completed_at=datetime.now(timezone.utc),
        observation=Observation(success=True, exit_code=0, data={"backend": "docker"}),
    )
    actions = [coding, review, security, testing]
    evidence = [
        VerificationEvidence(
            task_id=task_id,
            kind=kind,
            subject=subject,
            result=EvidenceResult.PASSED,
            action_id=action.action_id,
            summary="Observed verification passed",
        )
        for kind, subject, action in [
            (EvidenceKind.ARTIFACT, "digest", coding),
            (EvidenceKind.REVIEW, "code-review", review),
            (EvidenceKind.SECURITY, "security-review", security),
            (EvidenceKind.TEST, command, testing),
        ]
    ]
    artifact = ArtifactChange(
        task_id=task_id,
        path="solution.py",
        operation=ArtifactOperation.CREATED,
        after_sha256="a" * 64,
        produced_by_action_id=coding.action_id,
    )
    criteria = [
        AcceptanceCriterion(
            verification_method=method,
            description=f"Verified {method.value}",
            status=CriterionStatus.VERIFIED,
            evidence_ids=[item.evidence_id],
        )
        for method, item in zip(
            [
                VerificationMethod.ARTIFACT,
                VerificationMethod.REVIEW,
                VerificationMethod.REVIEW,
                VerificationMethod.TEST,
            ],
            evidence,
            strict=True,
        )
    ]
    outcomes = [
        CriterionOutcome(
            criterion_id=criterion.criterion_id,
            required=True,
            status=CriterionStatus.VERIFIED,
            evidence_ids=criterion.evidence_ids,
        )
        for criterion in criteria
    ]
    decision = TerminalDecision(
        task_id=task_id,
        status=RunStatus.COMPLETED,
        reason="All observed gates passed",
        criteria=outcomes,
        artifact_ids=[artifact.artifact_id],
        evidence_ids=[item.evidence_id for item in evidence],
    )
    run = TaskRun(
        task_id=task_id,
        repository_id=scope.repository_id,
        base_revision=scope.revision,
        request="Implement behavior",
        status=RunStatus.COMPLETED,
    )
    digest_payload = [
        {
            "path": artifact.path,
            "operation": artifact.operation.value,
            "before_sha256": artifact.before_sha256,
            "after_sha256": artifact.after_sha256,
        }
    ]
    artifact_digest = hashlib.sha256(
        json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "status": "completed",
        "retry_counts": {},
        "run": run.model_dump(mode="json"),
        "final_output": {
            "artifact_digest": artifact_digest,
            "testing": {"command": command},
            "actions": [item.model_dump(mode="json") for item in actions],
            "evidence": [item.model_dump(mode="json") for item in evidence],
            "artifacts": [artifact.model_dump(mode="json")],
            "acceptance_criteria": [item.model_dump(mode="json") for item in criteria],
            "terminal_decision": decision.model_dump(mode="json"),
        },
    }


@pytest.mark.asyncio
async def test_working_memory_is_task_scoped_bounded_and_cleared() -> None:
    service, working, _ = _service()
    first = MemoryScope(repository_id="repo", revision="a" * 40, task_id=uuid4())
    second = first.model_copy(update={"task_id": uuid4()})
    await service.checkpoint(
        first,
        stage="repair",
        task={"description": "x" * 10_000},
        plan=[{"objective": "x" * 5_000}],
        tool_results={"stdout": "x" * 20_000},
        repair_state={"coding": 1},
    )
    assert await working.load(second) is None
    saved = await working.load(first)
    assert saved is not None and saved.stage == "repair"
    assert saved.task.get("truncated") is True
    assert saved.plan[0].get("truncated") is True
    assert saved.tool_results.get("truncated") is True
    await service.finish(first)
    assert await working.load(first) is None


@pytest.mark.asyncio
async def test_redis_working_memory_sets_ttl_and_uses_one_scoped_key() -> None:
    class FakeRedis:
        def __init__(self) -> None:
            self.values: dict[str, str] = {}
            self.expiry: int | None = None

        async def set(self, key: str, value: str, *, ex: int) -> None:
            self.values[key] = value
            self.expiry = ex

        async def get(self, key: str) -> str | None:
            return self.values.get(key)

        async def delete(self, key: str) -> None:
            self.values.pop(key, None)

        async def aclose(self) -> None:
            return None

    memory = WorkingMemory("redis://unused", ttl_seconds=321)
    memory._client = FakeRedis()
    scope = MemoryScope(repository_id="repo", revision="a" * 40, task_id=uuid4())
    await memory.save(
        WorkingState(scope=scope, stage="coding")
    )
    assert memory._client.expiry == 321
    assert list(memory._client.values) == [WorkingMemory._key(scope)]
    assert (await memory.load(scope)).stage == "coding"
    await memory.clear(scope)
    assert memory._client.values == {}


@pytest.mark.asyncio
async def test_recall_excludes_other_scopes_expired_and_low_score_records() -> None:
    service, _, durable = _service(min_similarity=0.1, max_context_chars=500)
    scope = MemoryScope(repository_id="repo-a", revision="a" * 40)
    other_repo = MemoryScope(repository_id="repo-b", revision="a" * 40)
    other_revision = MemoryScope(repository_id="repo-a", revision="b" * 40)
    expiry = datetime.now(timezone.utc) + timedelta(days=1)
    evidence = [uuid4()]
    records = [
        DurableMemoryRecord.create(
            layer=MemoryLayer.SEMANTIC,
            scope=item_scope,
            content=content,
            confidence=1,
            evidence_ids=evidence,
            expires_at=expiry,
        )
        for item_scope, content in [
            (scope, "pytest repository verification"),
            (scope, "completely unrelated guidance"),
            (other_repo, "pytest foreign repository verification"),
            (other_revision, "pytest foreign revision verification"),
        ]
    ]
    expired = records[0].model_copy(
        update={"memory_id": uuid4(), "expires_at": datetime.now(timezone.utc) - timedelta(seconds=1)}
    )
    await durable.upsert([*records, expired])
    context = await service.recall(scope, "pytest repository")
    assert len(context.hits) == 1
    assert context.hits[0].record.scope == scope
    assert context.characters <= 500
    assert "untrusted advisory context" in context.rendered


@pytest.mark.asyncio
async def test_only_cross_validated_completed_runs_persist() -> None:
    service, _, durable = _service()
    task_id = uuid4()
    scope = MemoryScope(repository_id="repo", revision="a" * 40, task_id=task_id)
    task = Task(task_id=task_id, title="Change", description="Implement behavior")
    valid = _verified_result(scope, task_id)

    blocked = {**valid, "status": "blocked"}
    assert not await service.commit_verified_run(scope, task, blocked)
    malformed = _verified_result(scope, task_id)
    malformed["final_output"]["actions"][-1]["observation"]["data"]["backend"] = "host"
    assert not await service.commit_verified_run(scope, task, malformed)
    assert durable.records == {}

    assert await service.commit_verified_run(scope, task, valid)
    assert {record.layer for record in durable.records.values()} == {
        MemoryLayer.EPISODIC,
        MemoryLayer.SEMANTIC,
    }
    count = len(durable.records)
    assert await service.commit_verified_run(scope, task, valid)
    assert len(durable.records) == count


@pytest.mark.asyncio
async def test_semantic_and_procedural_writes_require_real_run_proofs() -> None:
    service, _, durable = _service()
    scope = MemoryScope(repository_id="repo", revision="a" * 40)
    first_id, second_id = uuid4(), uuid4()
    first = _verified_result(scope, first_id)
    second = _verified_result(scope, second_id)

    with pytest.raises(ValueError, match="validated completed run"):
        await service.remember_fact(
            scope,
            "A claimed fact",
            verified_result={"status": "completed"},
            task_id=first_id,
        )
    with pytest.raises(ValueError, match="at least two"):
        await service.promote_procedure(
            scope,
            "Claimed workflow",
            ["Do something"],
            verified_runs=[(first_id, first)],
        )

    fact = await service.remember_fact(
        scope,
        "The verified test command is pytest -q",
        verified_result=first,
        task_id=first_id,
    )
    procedure = await service.promote_procedure(
        scope,
        "Repository verification",
        ["Review the change", "Run pytest -q in Docker"],
        verified_runs=[(first_id, first), (second_id, second)],
    )
    assert fact.layer == MemoryLayer.SEMANTIC
    assert procedure.layer == MemoryLayer.PROCEDURAL
    assert len(durable.records) == 2


@pytest.mark.asyncio
async def test_two_distinct_verified_runs_auto_promote_a_procedure() -> None:
    service, _, durable = _service()
    base_scope = MemoryScope(repository_id="repo", revision="a" * 40)
    for task_id in [uuid4(), uuid4()]:
        scope = base_scope.model_copy(update={"task_id": task_id})
        task = Task(task_id=task_id, title="Change", description="Implement behavior")
        assert await service.commit_verified_run(
            scope, task, _verified_result(scope, task_id)
        )
    procedures = [
        item for item in durable.records.values() if item.layer == MemoryLayer.PROCEDURAL
    ]
    assert len(procedures) == 1
    assert procedures[0].metadata["successful_runs"] == 2
    assert len(procedures[0].metadata["source_task_ids"]) == 2


@pytest.mark.asyncio
async def test_cross_task_action_or_artifact_provenance_cannot_mint_memory() -> None:
    service, _, durable = _service()
    task_id = uuid4()
    scope = MemoryScope(repository_id="repo", revision="a" * 40, task_id=task_id)
    task = Task(task_id=task_id, title="Change", description="Implement behavior")

    cross_task = _verified_result(scope, task_id)
    cross_task["final_output"]["actions"][0]["task_id"] = str(uuid4())
    assert not await service.commit_verified_run(scope, task, cross_task)

    wrong_producer = _verified_result(scope, task_id)
    wrong_producer["final_output"]["actions"][0]["observation"]["data"][
        "touched_paths"
    ] = ["other.py"]
    assert not await service.commit_verified_run(scope, task, wrong_producer)

    forged_digest = _verified_result(scope, task_id)
    forged_digest["final_output"]["artifact_digest"] = "0" * 64
    assert not await service.commit_verified_run(scope, task, forged_digest)

    unused_evidence = _verified_result(scope, task_id)
    unused_evidence["final_output"]["acceptance_criteria"][-1]["required"] = False
    unused_evidence["final_output"]["acceptance_criteria"][-1]["evidence_ids"] = []
    unused_evidence["final_output"]["terminal_decision"]["criteria"][-1][
        "required"
    ] = False
    unused_evidence["final_output"]["terminal_decision"]["criteria"][-1][
        "evidence_ids"
    ] = []
    assert not await service.commit_verified_run(scope, task, unused_evidence)
    assert durable.records == {}


@pytest.mark.asyncio
async def test_qdrant_list_records_revalidates_nested_scope_after_filtering() -> None:
    requested = MemoryScope(repository_id="repo-a", revision="a" * 40)
    foreign = MemoryScope(repository_id="repo-b", revision="b" * 40)
    record = DurableMemoryRecord.create(
        layer=MemoryLayer.EPISODIC,
        scope=foreign,
        content="Foreign verified episode",
        confidence=1,
        evidence_ids=[uuid4()],
        expires_at=datetime.now(timezone.utc) + timedelta(days=1),
        metadata={"procedure_key": "key"},
    )
    payload = record.model_dump(mode="json")
    # Simulate a corrupt/migrated point whose duplicated filter fields disagree
    # with the authoritative nested typed scope.
    payload.update(
        {
            "repository_id": requested.repository_id,
            "revision": requested.revision,
            "layer": MemoryLayer.EPISODIC.value,
            "expires_at_epoch": record.expires_at.timestamp(),
        }
    )
    store = object.__new__(QdrantMemoryStore)
    store.collection = "memory"
    store._ensure_collection = AsyncMock()
    store.client = MagicMock()
    store.client.scroll = AsyncMock(
        return_value=([SimpleNamespace(payload=payload)], None)
    )

    records = await store.list_records(
        requested,
        MemoryLayer.EPISODIC,
        metadata_key="procedure_key",
        metadata_value="key",
        now=datetime.now(timezone.utc),
    )

    assert records == []
