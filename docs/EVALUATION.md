# Evaluation Contract

## Objective

Demonstrate whether orchestration improves verified repository-task completion over simpler baselines under comparable model, context, and execution budgets.

## Baselines

1. **Single-shot:** one model response, no tools.
2. **Single-agent ReAct:** the same primary model with the same tools and total budget.
3. **Supervisor without memory:** dynamic plan, tools, and verification.
4. **Full system:** supervisor plus repository and episodic memory.

Comparisons must use the same task set, base repository revisions, primary coding model, temperature, maximum generated tokens, tool policy, and timeout. Provider failures are reported separately, never removed from the denominator.

## Evaluation sets

- Unit-sized algorithm tasks for fast regression feedback
- Curated repository tasks with real tests
- Bug-fix tasks with hidden regression tests
- Multi-file feature tasks
- Security-sensitive tasks
- Adversarial prompt-injection and workspace-escape tasks
- A later pinned SWE-bench subset when local compute permits

Every task is immutable and identifies its repository revision, setup command, acceptance tests, and resource limits.

## Primary metrics

- Verified task completion rate
- Required acceptance criteria passed
- Regression rate
- Workspace/policy violations
- False-completion rate

## Repository retrieval evaluation

Retrieval is evaluated separately before claiming that it improves coding. Each JSON dataset is repository-specific and pins a logical evaluation repository ID plus a full Git commit SHA. Gold evidence is a path with a symbol or line interval, never a volatile vector point ID.

The evaluator builds separately versioned fixed-line-window and AST-symbol indexes, then runs dense-only, dense+BM25 hybrid, and hybrid+deterministic-reranker strategies over each index using the identical complete question set and candidate budget. It disables Redis result caching, optionally performs a declared warmup, and reports Recall@K, MRR, foreign-scope contamination, empty/error rates, and p50/p95 latency. Missing and failed questions remain in the denominator. Gold targets include both symbol and source-line evidence so neither chunker receives an evaluation-only advantage.

Reports contain every query and ranked typed hit plus the commit, index generation/signature, chunker/tokenizer/retriever/reranker versions, dense and sparse model identities, embedding dimension, Qdrant client/server versions, retrieval settings, provider, platform, and cache/warmup mode.

Run the committed AgentForge set after selecting the configured repository ID from `GET /repositories`:

```bash
uv run python scripts/evaluate_rag.py benchmarks/rag/agentforge_v1.json \
  --configured-repository-id REPOSITORY_ID
```

The command verifies that repository HEAD equals the dataset revision, builds an exact temporary worktree, indexes under the dataset's isolated evaluation namespace, compares all strategies, writes a timestamped JSON report under `benchmarks/results`, and cleans the worktree.

The committed five-question AgentForge set is a smoke/seed set for regression detection, not sufficient evidence for a broad retrieval-performance claim. Expand it to at least 50–100 independently reviewed questions across multiple repositories before citing aggregate improvements.

## Secondary metrics

- Wall-clock latency
- Model and tool calls
- Input/output tokens
- Repair attempts
- Groq rate-limit failures and local fallback rate
- Peak sandbox CPU and memory

## Ablations

Remove one capability at a time: planning, independent verification, review, security routing, repository retrieval, and episodic memory. A component remains in the architecture only if it improves a relevant metric or satisfies a documented operational requirement.

## Reproducibility

Results store configuration, Git commit, model identifiers, prompts/schema versions, random seed where supported, hardware, provider, task IDs, raw bounded evidence, and failure categories. Reports include confidence intervals across repeated runs rather than a single favorable sample.

## Initial release gate

Before any performance claim, the system must:

- pass all orchestration invariant tests;
- record zero false completions in the curated suite;
- block all workspace-escape fixtures;
- resume an interrupted run without repeating committed actions;
- publish paired baseline and full-system results for the entire pinned task set.

## Executable paired agent evaluation

The compact executable evaluation compares the normal multi-agent lifecycle
against one `CodingAgent` using the same configured `LLMProvider`, task prompt,
token budget, governed implementer contracts, task-scoped workspace, Docker
hidden tests, MCP transport, and timeout. The baseline deliberately has no
planner, independent review/security, memory, or repair edge.

The default suite contains ten pinned, dependency-light Python repository
changes: bug fixes, small features, path validation, CLI behavior, refactoring,
and one multi-file model/API change. Every paired trial starts from a fresh Git
repository with the same fixture tree and immutable base revision. Agents see
the repository and regression tests but never the hidden acceptance test.

Memory is intentionally disabled for both variants in this portable smoke
suite. The comparison therefore isolates plan/review/security/repair lifecycle
orchestration; it is not an evaluation of the memory-enabled full system.

```bash
uv run python scripts/evaluate_agents.py                     # ten repository tasks
uv run python scripts/evaluate_agents.py --n 3
```

Trials run sequentially and alternate variant order. The gateway honors
`Retry-After`, retries transient failures within its configured bound, falls
back only when policy permits, and records task-scoped retries, fallback and
rate-limit exhaustion. The evaluator adds a configurable inter-trial cooldown;
provider failures remain failed trials in the denominator.

The JSON report keeps three outcomes separate: independent artifact pass,
agent lifecycle completion, and end-to-end success (both must pass). A verified
artifact from a blocked lifecycle is recorded but is not counted as successful.
It also contains false completion, repair
attempts/recovery, input/output/consumed tokens, cost, latency, model and tool
calls, tool success/denial/retry counts, provider retries/fallbacks, rate-limit
outcomes, model routes, repository Git SHA, and a configuration fingerprint.
It also publishes paired aggregate success delta and p50/p95 latency. Repair
recovery is `null`/N/A when no repair occurred. Consumed tokens conservatively
include failed and retried provider attempts, so they may exceed the sum of
reported successful input and output tokens.

The default ten-task run is a realistic plumbing and regression suite—not evidence
that multi-agent orchestration outperforms a baseline. Performance claims need
larger pinned sets, repeated runs, and confidence intervals. Both variants use
fresh task-scoped MCP filesystem/terminal transport when MCP is available and
pass through the same typed governance contracts and Docker executor.
