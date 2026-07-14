# Authoritative State Model

The implementation should express these records as versioned Pydantic models and persist them in PostgreSQL. IDs remain stable for the entire run.

## TaskRun

```json
{
  "schema_version": 1,
  "task_id": "uuid",
  "repository_id": "stable repository identity",
  "base_revision": "git commit hash",
  "request": "user request",
  "status": "intake|exploring|planning|executing|verifying|reviewing|completed|blocked|failed",
  "current_plan_revision": 1,
  "budgets": {
    "deadline_seconds": 900,
    "model_calls": 30,
    "tool_calls": 100,
    "repair_attempts": 3
  },
  "created_at": "timestamp",
  "updated_at": "timestamp"
}
```

## AcceptanceCriterion

```json
{
  "criterion_id": "uuid",
  "description": "Observable behavior that must hold",
  "required": true,
  "verification_method": "test|command|artifact|review|user_approval",
  "status": "unverified|verified|failed|unknown",
  "evidence_ids": ["uuid"]
}
```

## PlanStep

```json
{
  "step_id": "uuid",
  "plan_revision": 1,
  "worker": "explorer|implementer|tester|reviewer|security|verifier",
  "objective": "bounded objective",
  "depends_on": ["step-id"],
  "required_capabilities": ["read_file"],
  "status": "pending|ready|running|succeeded|failed|skipped|blocked",
  "attempt": 1
}
```

## Action and Observation

```json
{
  "action_id": "uuid",
  "task_id": "uuid",
  "step_id": "uuid",
  "kind": "tool_call|model_call|approval_request|state_transition",
  "request": {},
  "started_at": "timestamp",
  "completed_at": "timestamp",
  "observation": {
    "success": true,
    "exit_code": 0,
    "stdout": "bounded output",
    "stderr": "bounded output",
    "duration_ms": 123,
    "policy_violations": []
  }
}
```

## ArtifactChange

```json
{
  "artifact_id": "uuid",
  "task_id": "uuid",
  "path": "repository-relative path",
  "operation": "created|modified|moved|deleted",
  "before_sha256": "hash or null",
  "after_sha256": "hash or null",
  "produced_by_action_id": "uuid"
}
```

## VerificationEvidence

```json
{
  "evidence_id": "uuid",
  "task_id": "uuid",
  "kind": "test|lint|typecheck|security|artifact|review",
  "subject": "criterion, command, or artifact",
  "result": "passed|failed|unknown",
  "action_id": "uuid",
  "summary": "human-readable result"
}
```

## TerminalDecision

```json
{
  "task_id": "uuid",
  "status": "completed|blocked|failed",
  "reason": "explicit termination reason",
  "criteria": [{"criterion_id": "uuid", "status": "verified"}],
  "unresolved_risks": [],
  "artifact_ids": ["uuid"],
  "evidence_ids": ["uuid"]
}
```

## Invariants

1. `task_id`, `repository_id`, and `base_revision` never change during a run.
2. Every artifact change is caused by a recorded action.
3. Every required criterion must be verified before `completed`.
4. Failed or unknown required evidence prevents `completed`.
5. Plan revisions are append-only; replanning never rewrites history.
6. Retried actions use new action IDs and increment the step attempt.
7. Tool and model failures remain visible in the final report.
