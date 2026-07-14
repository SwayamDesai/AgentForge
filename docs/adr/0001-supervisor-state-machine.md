# ADR 0001: Hierarchical Supervisor-Worker State Machine

- Status: Accepted
- Date: 2026-07-13

## Context

The prototype always sends work through five prompted roles. Its LLM-generated plan does not control execution, failures can be treated as success, and responsibility for task state is unclear. Free-model rate limits and local hardware also make unconstrained agent conversation inefficient.

## Decision

Use one authoritative supervisor that advances a durable state machine and delegates bounded work to specialized workers. Workers return schema-validated observations. The supervisor alone may update the plan, consume budgets, request approval, or terminate the task.

Use dynamic fan-out/fan-in only for independent checks such as review, security analysis, and test selection. Use targeted diagnose-and-repair loops for failed criteria. Persist checkpoints and audit events in PostgreSQL.

## Consequences

### Benefits

- deterministic routing and termination;
- simpler debugging and replay;
- explicit budgets and human approval gates;
- efficient use of local and free-tier models;
- meaningful orchestration ablations;
- no dependency on agents agreeing through conversation.

### Costs

- more schema and transition design up front;
- workers must return structured results;
- durable idempotency and recovery require integration testing;
- the supervisor can become complex unless transition responsibilities remain narrow.

## Rejected alternatives

- **Fixed five-stage pipeline:** simple, but not meaningfully adaptive.
- **Peer-to-peer agent chat:** expensive, difficult to constrain, and hard to evaluate.
- **One unconstrained ReAct agent:** useful as a baseline, but weak for policy separation and independent verification.
- **Distributed message bus per agent:** premature until throughput measurements require independently scaled workers.
