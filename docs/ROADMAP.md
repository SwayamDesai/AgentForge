# Rebuild Roadmap

## Milestone 0 — Truthful baseline

- Freeze the current benchmark results as historical prototype data.
- Add a small pinned repository-task suite.
- Measure the current pipeline and single-agent baseline without marketing claims.
- Mark disconnected components as experimental or remove them.

## Milestone 1 — Trustworthy core

- Introduce versioned task, criterion, plan, action, observation, artifact, evidence, and terminal-decision models.
- Preserve task identity across memory, retry, worker, API, and workspace boundaries. *(foundation implemented)*
- Replace filename regexes with a deterministic artifact manifest. *(implemented)*
- Capture real command exit codes. *(implemented for filesystem MCP commands)*
- Implement fail-closed terminal invariants. *(implemented for the core lifecycle)*
- Add end-to-end tests for failure, timeout, retry, and artifact isolation. *(core lifecycle cases implemented)*

## Milestone 2 — Safe vertical slice

- Create an isolated execution backend with resource and network policies. *(Docker execution implemented for the Python profile)*
- Build on the implemented allowlisted discovery, exact-commit worktrees, and deterministic repository exploration with Git diff capture.
- Support one bounded code change, focused tests, regression verification, and an evidence report.
- Add approval gates for consequential actions. *(implemented for typed destructive filesystem, narrow GitHub file, and browser navigation actions)*

## Milestone 3 — Dynamic orchestration

- Make the planner produce executable, schema-validated steps. *(fixed typed topology implemented)*
- Add supervisor routing, budgets, plan revisions, and targeted diagnose/repair loops. *(bounded repair implemented; durable plan history remains)*
- Add conditional fan-out for independent review and security checks. *(implemented)*
- Persist graph checkpoints and execution leases in PostgreSQL. *(implemented with PostgreSQL LangGraph checkpoints, atomic leases, heartbeats, cancellation, resume, and startup recovery)*
- Enforce typed, least-privilege MCP capabilities at runtime with tool budgets, protected paths, secret suppression, idempotent mutation handling, safe read retry, and structured audit observations. *(implemented for autonomous filesystem and Python verification tools)*
- Add a separate human approval workflow before enabling destructive filesystem, GitHub, or browser side effects. *(implemented with signed task/action-bound one-use approvals; broad push and arbitrary browser execution remain denied)*

## Milestone 4 — Models and memory

- Add a provider-neutral local/Groq model gateway with rate-limit-aware routing. *(implemented with role routes, transient retry/fallback, token budgets, safe inference caches, batching, and metrics)*
- Benchmark candidate models per worker role rather than selecting by reputation.
- Index repository context by repository and commit. *(implemented: atomic scoped RAG, batching, embedding reuse, and retrieval cache)*
- Add exact repository/revision-scoped four-layer memory. *(implemented: Redis working snapshots plus verified-only Qdrant episodic, semantic, and procedural records)*
- Evaluate whether recalled memory improves task success or token use without increasing contamination. *(pending)*

## Milestone 5 — Evaluation and product polish

- Run paired baselines and orchestration ablations.
- Add traces, cost/token budgets, latency metrics, and failure taxonomy dashboards.
- Update API, CLI, and UI to display plans, evidence, approvals, artifacts, honest terminal states, and task telemetry. *(API/UI observability and lifecycle controls implemented; CLI parity remains)*
- Rewrite the README from measured behavior and publish reproducible results.

## Next implementation slice

Add orchestration-level evaluation: pinned Python repository tasks, a single-agent baseline, memory-on/off ablations, task success, repair rate, token use, latency, and contamination checks. Do not claim memory improves outcomes until those measurements support it.
