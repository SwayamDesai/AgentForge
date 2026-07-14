# AgentForge Product Specification

## Product statement

AgentForge is a repository-level coding agent that turns a scoped engineering request into a verified patch and an auditable evidence report.

The system is successful only when it can:

1. inspect an existing repository without overwriting unrelated work;
2. translate the request into explicit acceptance criteria;
3. make a minimal, reviewable change;
4. verify the change with deterministic tools; and
5. report `completed`, `blocked`, or `failed` truthfully.

The number of agents, model calls, or infrastructure components is not a product outcome.

## Primary user

A software engineer who wants help implementing or repairing a well-scoped change in a local Git repository while retaining control over consequential actions.

## Core workflow

1. **Intake** — validate the request, repository, constraints, and execution budget.
2. **Explore** — inspect repository structure, relevant code, tests, configuration, and Git state.
3. **Specify** — produce measurable acceptance criteria and identify risks.
4. **Plan** — create a dependency-aware plan using only the workers needed for the task.
5. **Implement** — apply small patches and record every changed artifact.
6. **Observe** — capture structured tool output, including exit codes and diagnostics.
7. **Verify** — run focused checks, then the appropriate regression checks.
8. **Review** — inspect the actual diff for correctness, maintainability, and risk.
9. **Terminate** — return an evidence-backed terminal status.

## Terminal status contract

- `completed`: every required acceptance criterion is verified and no blocking risk remains.
- `blocked`: progress requires user authority, unavailable infrastructure, or missing information.
- `failed`: an attempted in-scope execution cannot satisfy the criteria within its budget.

A timeout, malformed model response, missing test result, or unresolved blocker can never be converted into `completed`.

## Required output

Every run returns:

- the original task and stable task ID;
- acceptance criteria and their verification status;
- the plan and material plan revisions;
- files created, modified, moved, or deleted;
- commands executed with exit codes and bounded output;
- test, lint, type-check, and security evidence where applicable;
- unresolved risks and assumptions;
- model/tool usage, latency, and retry counts;
- the final terminal status and reason.

## Safety boundary

Read-only repository inspection is automatic. File modifications are limited to the selected repository. Generated commands execute in an isolated environment with explicit CPU, memory, process, time, filesystem, secret, and network policies.

Publishing, pushing, deleting repositories, applying migrations, accessing secrets, enabling network access, or installing unapproved dependencies requires policy approval.

## Non-goals for the first production-quality release

- Autonomous deployment to production
- Unsupervised GitHub pushes or pull-request merges
- General-purpose computer use
- A social conversation between many unconstrained agents
- Reusing complete solutions based only on embedding similarity
- Claiming crash recovery, security, or benchmark gains without tests proving them

## Initial success criteria

The first release is credible when it can complete a curated set of repository tasks with:

- stable task and artifact identity;
- no writes outside the target repository;
- deterministic, fail-closed verification;
- resumable state after process restart;
- a complete audit trail;
- better verified-task completion than the same coding model in a single-shot baseline under a comparable budget.
