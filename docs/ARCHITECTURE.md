# Target Architecture

## Orchestration model

AgentForge uses a hierarchical supervisor-worker state machine. One supervisor owns authoritative state, budgets, routing, policy checks, and termination. Workers receive bounded assignments and return structured results; they do not freely delegate or mutate global state.

```text
spec (failing test) -> code -> observed diff -> static checks
     -> review (advisory) -> container test -> finalize
                    ^                              |
                    +-------- bounded repair ------+
```

The plan is executable data. It controls which workers run, their dependencies, and the checks required before downstream steps become eligible.

The lifecycle opens with a specification gate. The request is expressed as one acceptance test, which must be observed failing in the restricted container before any production code is written; a task whose acceptance cannot be observed failing is returned as underspecified rather than implemented on a guess. The spec capability may write only test files, so it cannot satisfy its own criterion, and the command it proposes must name the authored test so an unrelated pre-existing failure cannot stand in for it. This is also the only step that defines the work: the plan itself is deterministic, because the topology is fixed and a model-written plan could not change what runs. The gate only closes as a pair of observations: verification re-runs the authored test and requires it to pass, having first confirmed the authored file still exists with an unchanged digest. Deleting or weakening the acceptance test therefore blocks the run instead of removing the obligation.

A criterion whose gate could not apply to a change — no changed Python artifacts to compile, or an advisory review that never returned a verdict — is recorded as unknown and not required, together with an unresolved risk. Reporting it as verified would overstate the evidence; reporting it as a required failure would block changes the gate does not apply to. Model judgement is advisory. Review findings are recorded as unresolved risks on the terminal decision and as advisory (non-required) criteria, because an unverified opinion with veto power produces false failures. Security is no longer a model judgement at all: a bandit scan over the changed files, at medium severity and above, produces required evidence with an exit code behind it. A scanner can be wrong, but it is wrong reproducibly, and its finding cites a rule and a line. That scan is currently **disabled by default** (`SECURITY_SCAN_ENABLED=false`) because its coverage is narrow — Python only, changed files only, and blind to generic key-shaped literals, which the write-time governance secret scan catches instead. A disabled gate is absent rather than passed: no plan step, no evidence, no acceptance criterion, no unresolved risk.

Gates are ordered by cost. Deterministic checks — syntax compilation of the changed Python artifacts, plus lint when the repository configures ruff — run in the same restricted executor as the tests and always precede model review, so a change that cannot compile never consumes a review or security call. Checks are scoped to the observed change set, so a repository's pre-existing violations cannot block an unrelated change, and any path that cannot be expressed as an unambiguous shell-free argument is reported as skipped rather than silently dropped.

A change is classified structurally by blast radius — sensitive path tokens, deletions, and change size — not by anything a model asserts about it. The tier is recorded on the result so a change touching security-relevant paths is visible after the fact. A trivial change may skip advisory review, but only when that is explicitly enabled, because skipping removes a signal; a skipped review is recorded as not-run rather than as an approval it never received.

There is no human gate before completion. An unattended run has nobody to ask, and a gate that always times out is not a control — it is latency. Destructive *tools* still require explicit approval and deny without it; what was removed is the approval step in front of finalizing an already-verified change.

A repair continues the implementer's conversation rather than rebuilding its prompt. The carried history is bounded in both message count and bytes, pins the system turn and the original brief, and is only ever cut at an exchange boundary — an orphaned tool result is rejected by every hosted provider. The repair turn therefore contains the new failure alone, and superseded gate results are cleared so an earlier attempt's failure cannot be replayed against code that has since changed.

Every node boundary re-checks the run's declared budgets (wall clock, model calls, tool calls). Exhaustion blocks the run with the reason rather than failing it, keeping the distinction between "a gate did not pass" and "the system broke" intact for the failure-category metrics. A repair loop whose newest failure repeats an earlier failure signature against an identical artifact digest is blocked immediately, because a further attempt would only spend budget.

## System architecture

```mermaid
flowchart LR
    USER["User"] --> SUP["Supervisor"]
    SUP --> WORKERS["Specialist agents"]
    WORKERS --> MODELS["Groq primary<br/>Local fallback"]
    WORKERS --> TOOLS["Repository and test tools"]
    TOOLS --> EVIDENCE["Code changes and test evidence"]
    EVIDENCE --> SUP
    SUP <--> STATE[("State and memory")]
    SUP --> RESULT["Verified result"]
```

PostgreSQL is the source of truth. Redis, Qdrant, model output, and worker-local state cannot independently declare a task complete.

## Runtime control flow

```mermaid
flowchart TD
    TASK["User task"] --> UNDERSTAND["Understand repository"]
    UNDERSTAND --> PLAN["Create plan"]
    PLAN --> SPEC["Author failing acceptance test"]
    SPEC --> CODE["Implement change"]
    CODE --> CHECK["Deterministic syntax, lint and security checks"]
    CHECK --> REVIEW["Review observed changes"]
    REVIEW --> VERIFY["Run configured tests in Docker"]
    VERIFY --> PASS{"Every required gate passes?"}
    PASS -->|"yes"| DONE["Return verified result"]
    PASS -->|"no"| FIX["Diagnose and repair"]
    FIX --> CODE
```

## Worker capabilities

- **Explorer** — maps repository structure and retrieves directly relevant context.
- **Planner** — defines acceptance criteria, risks, dependencies, and steps.
- **Implementer** — applies a bounded patch to named artifacts.
- **Spec author** — expresses the request as one acceptance test and observes it failing before implementation. Writes test files only. Locating the code to change is left to the implementer's own search tools.
- **Static checker** — runs deterministic, model-free syntax and lint commands over the observed change set before any review.
- **Tester** — creates or updates tests and selects focused commands.
- **Reviewer** — evaluates the actual diff and verification evidence. Advisory.
- **Security scan** — deterministic bandit run over the changed files, scoped and blocking. Not an agent, and off by default (see above).
- **Verifier** — independently resolves every acceptance criterion to verified, failed, or unknown.

Workers are capabilities, not mandatory personas. Simple tasks may use only Explorer, Implementer, and Verifier.

## Authoritative state

PostgreSQL stores API task records, append-only task events, execution logs, repository-index publication metadata, and an execution-control row per task. The execution row is a durable queue/lease: workers claim it atomically, heartbeat stage/progress, and finish it in an explicit terminal state. Startup redispatches persisted queued work and atomically requeues leases whose heartbeat is stale. Celery remains an optional transport; PostgreSQL owns execution truth.

LangGraph uses `AsyncPostgresSaver` in normal operation. Every task ID is its graph thread ID, so a process interruption retains the last completed node boundary. Resume is allowed only when the checkpoint has unfinished nodes; completed graphs cannot be replayed as resumes. The in-memory saver is an explicit development/test fallback when durable checkpoints are disabled.

## Tools and artifacts

Autonomous tools are exposed through one task-and-agent-bound governance scope. Canonical Pydantic contracts validate arguments before the MCP or local fallback backend is reached. Runtime authorization—not prompt text or schema filtering—enforces least privilege: the implementer receives scoped read/write/search and approved Python verification commands; the supervisor receives read-only repository access; the verifier receives command execution only; the spec author receives read/search access plus a two-write, two-command budget so it can author one test file and observe it failing, and nothing else; reviewer and security workers receive no tools.

The policy rejects traversal, canonical symlink escapes, protected metadata, private-key paths, secret-like content, shell composition, and non-allowlisted executables. Consequential filesystem deletion/moves, narrow GitHub file/PR/issue writes, and browser navigation/click/fill/screenshot actions pause before execution. The runtime creates the request from the exact validated action; the local UI/API may approve or reject it. HMAC-signed tokens bind request, task, actor, tool, canonical argument hash, expiry, and nonce, and Redis atomically consumes each approval once. The token is never returned to clients, policy checks still run before approval, and Redis/signing-key failure denies the action. Broad repository pushes, repository creation, and arbitrary browser JavaScript remain unavailable. Each task gets repository-rooted filesystem/terminal MCP and an optional repository-rooted browser MCP; GitHub is an optional separately credentialed MCP. MCP subprocesses receive a minimal environment and isolated HOME rather than inherited host credentials.

Each invocation creates a typed observation containing task, actor, call ID, effect, decision/error code, timing, attempts, output size, truncation and hashed idempotency identity. Repeated idempotent mutations execute the backend once but still receive a fresh audit record and consume call/output budgets. Only read-only transient transport failures receive one bounded retry. Outputs are size-bounded and secret-like output or error material is suppressed. Command results require Docker backend and image identity.

The final run retains these tool observations. A deterministic evaluation contract reports tool-selection accuracy, argument correctness, task success, transient recovery, unnecessary-call rate and policy-denial rate.

The artifact manifest is the only source of truth for generated or modified files. Model prose is never parsed to discover files. The implementation hashes the task workspace before coding and after each attempt, then binds final evidence to the verified manifest digest.

## Verification model

Deterministic evidence has priority over model judgment:

1. repository and policy invariants;
2. compiler and syntax checks;
3. focused tests;
4. configured regression tests;
5. lint and type checks;
6. deterministic security scans, when enabled;
7. LLM review of the observed changed files.

LLM review can identify risks or request more evidence, but it cannot turn a failing deterministic check into a pass. Missing, malformed, timed-out, or non-zero container evidence blocks completion.

## Execution isolation

Each run receives a disposable container or equivalent sandbox containing a controlled copy/worktree of the repository. Network access is denied by default. Secrets are absent unless a policy-approved action explicitly mounts them. Resource and wall-clock limits are enforced outside the generated process.

The current foundation pins a task to a repository ID and commit, creates a detached per-task worktree, and starts a filesystem MCP server rooted at that worktree. Every command is delegated to a fresh Docker container using a fixed local image. The container has no network, no host environment, no capabilities, a read-only root filesystem, a bounded temporary filesystem, and CPU, memory, PID, file-descriptor, output, concurrency, and wall-clock limits. Only the task worktree is mounted read/write. A local-host file-lock lease provides one concurrency bulkhead across MCP and worker processes. Host and in-container deadlines, automatic removal, and stale-label reaping bound container lifetime even after abrupt worker death. Docker or image unavailability fails closed without host execution.

This is a strong process boundary, not a perfect hostile-code VM: the Docker daemon and kernel remain trusted. The prototype API therefore remains loopback-only with strict localhost CORS and must not be exposed remotely without authentication and a hardened worker boundary.

## Four-layer agent memory

- **Working memory** stores one bounded typed snapshot per active task in Redis: task, plan, tool results, stage, and repair counters. Keys include repository, revision, and task identity, have an explicit TTL, and are cleared after successful completion.
- **Episodic memory** stores a compact verified run outcome, changed artifacts, repair count, and verification summary.
- **Semantic memory** stores evidence-backed repository facts. The production completion path currently records the exact test command proven for that repository revision; callers cannot persist a fact using self-asserted evidence IDs.
- **Procedural memory** stores workflows promoted only after at least two distinct, successfully finalized runs prove the same repository verification procedure.

Episodic, semantic, and procedural records use one Qdrant collection as their declared durable source. Deterministic content identities provide idempotency. Every record carries confidence, evidence IDs, creation time, expiry, and exact `repository_id + revision` scope. Retrieval has mandatory scope filters, similarity and expiry gates, deterministic relevance/confidence/freshness ranking, a top-k limit, and a character budget. There is deliberately no unfiltered or cross-revision fallback.

Recalled text is labelled untrusted advisory context. Agents must validate it against the selected repository and current-run tools; old memory never grants a review/test pass or becomes evidence for the current terminal decision. Memory dependency failures degrade to an empty context and do not change an otherwise valid orchestration result.

### Repository intelligence and RAG

Repository intelligence starts from sorted, Git-tracked files in a detached worktree whose `HEAD` must equal the requested full commit SHA. It records evidence-backed languages, manifests, direct dependencies, entry points, tests, components, important files, and explicit exclusion reasons. Secret-like, binary, oversized, vendored, generated, and escaping-symlink content is excluded.

The RAG index is immutable and scoped by `repository_id + commit SHA + index signature`. Python's standard AST and isolated Tree-sitter workers produce bounded symbol chunks with exact line ranges, symbol/parent metadata, and an explicit deterministic line fallback for malformed or unsupported syntax. Native Tree-sitter parsers run in short-lived subprocesses, so a grammar/runtime crash degrades one file instead of terminating repository indexing. Source files and selected high-value manifests/docs are indexed; lockfiles, snapshots, minified assets, and unsupported content are mapped but not embedded. Embeddings are reused by content hash/model/dimension/version and both embedding calls and Qdrant writes are bounded batches.

Index publication is two-phase: write an idempotent generation, verify its exact Qdrant point count, then atomically publish a PostgreSQL `READY` record. PostgreSQL advisory locks coalesce the same index across processes. Every point contains a named dense vector and a code-tokenized BM25 sparse vector using Qdrant's IDF modifier.

Retrieval requires a matching `READY` record and applies the same mandatory repository, revision, and generation filters to dense and sparse branches; missing scope never falls back to an unfiltered query. Reciprocal-rank fusion combines candidates without mixing incomparable raw score scales. A bounded deterministic code-relevance reranker then uses identifier, path, symbol, structural-quality, duplicate, and per-file diversity signals. It is deliberately not described as a neural cross-encoder. Redis keys include the complete snapshot, models, strategy, candidate budget, tokenizer, reranker, query, and filters. If one retrieval branch fails, the other may return explicitly degraded scoped results; two failures return empty context with diagnostics.

## Model routing without paid dependencies

The model gateway maps planning, coding/repair, review/security, and summarization/classification roles to ordered Groq/Ollama candidates. Only transient failures retry and fall back; permanent request/authentication errors fail immediately. Every provider attempt reserves a hard per-task token budget, missing usage is charged conservatively, and concurrent independent calls share the same ledger.

Exact and semantic inference caches are restricted to read-only summarization/classification workloads with no tool calls. Keys include provider/model, prompt version, schema and repository/revision scope; semantic reuse additionally requires an explicit repository and revision. Coding, plans, repair, review/security decisions, test evidence, and full lifecycle results are never cached. Embeddings are deduplicated and batched, independent inference calls use bounded concurrency, and the inference metrics endpoint reports cache hits, fallback/retry counts, provider usage, embedding batches, and estimated prompt-token savings.

All critical workflows have a local fallback. Provider failure changes the plan or produces a blocked/failed result; it does not silently fabricate approval.

## Observability

Every run exposes a trace keyed by task ID with state transitions, model calls, tool calls, artifact hashes, verification evidence, retries, latency, and token usage. Logs redact secrets and bound large outputs.

## Components intentionally excluded

RabbitMQ and multiple overlapping ad-hoc agent memory implementations are excluded until a measured requirement justifies them. Celery is optional for durable job dispatch; it is not itself the orchestration state.
