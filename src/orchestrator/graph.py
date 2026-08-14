"""Fail-closed LangGraph lifecycle for repository coding tasks.

The topology is intentionally explicit: plan -> code -> deterministic static
checks -> review/security -> container verification -> complete, with one
bounded repair edge back to code.  Model claims never substitute for observed
files or command evidence, and cheap deterministic gates always run before any
model review so a syntax error never costs a review call.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shlex
import subprocess
import inspect
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

import structlog
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.agents.coding import CodingAgent
from src.agents.review import ReviewAgent
from src.agents.spec import SpecAgent
from src.core.config import Settings
from src.core.llm import LLMProvider
from src.core.model_routing import TokenUsageSnapshot
from src.core.models import Task, TaskStatus
from src.core.run_models import (
    ArtifactChange,
    ArtifactOperation,
    AcceptanceCriterion,
    ActionKind,
    ActionRecord,
    CriterionOutcome,
    CriterionStatus,
    EvidenceKind,
    EvidenceResult,
    Observation,
    PlanStep,
    PlanStepStatus,
    RunBudgets,
    RunStatus,
    TaskRun,
    TerminalDecision,
    UnresolvedRisk,
    VerificationEvidence,
    VerificationMethod,
    WorkerType,
)
from src.mcp.client import MCPClientManager, TaskToolScope
from src.memory.models import MemoryScope
from src.memory.service import MemoryService
from src.orchestrator.planner import TaskPlanner
from src.orchestrator.state import OrchestratorState
from src.tools.registry import ToolRegistry
from src.tools.governance import (
    GovernedToolScope,
    ToolActor,
    ToolProfile,
    command_policy_error,
)
from src.approvals.service import ApprovalService

logger = structlog.get_logger(__name__)

_ROUTE_REPAIR = "repair"
_ROUTE_BLOCKED = "blocked"
_ROUTE_SPEC = "spec"
_ROUTE_CHECKS = "checks"
_ROUTE_REVIEW = "review"
_ROUTE_TEST = "test"
_ROUTE_FINALIZE = "finalize"
_AGENT_TIMEOUT_SECONDS = 250
_MAX_CHANGED_FILES = 20
_MAX_REVIEW_CHARS = 30_000
_DEFAULT_TEST_COMMAND = "pytest -q --tb=short"
# Paths handed to a container command must survive shell-free argv quoting and
# the command policy, so only unambiguous repository paths are ever passed.
_SAFE_COMMAND_PATH = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./-]*")
_RUFF_CONFIG_FILES = ("ruff.toml", ".ruff.toml")
_RISK_TRIVIAL = "trivial"
_RISK_NORMAL = "normal"
_RISK_RISKY = "risky"
_SNAPSHOT_SKIP_PARTS = {
    ".git",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
}


class OrchestrationCancelled(RuntimeError):
    """Raised at a durable graph boundary after cancellation is requested."""


class Orchestrator:
    """Coordinate agents and deterministic tools through auditable gates."""

    def __init__(
        self,
        settings: Settings,
        llm_provider: LLMProvider,
        tools: Any,
        rag_retriever: Any,
        memory_service: MemoryService | None = None,
        approval_service: ApprovalService | None = None,
        checkpointer: Any | None = None,
    ) -> None:
        self.settings = settings
        self.llm = llm_provider
        self.tools = tools
        self.rag = rag_retriever
        self.memory = memory_service
        self.approvals = approval_service
        self.planner = TaskPlanner(settings, llm_provider)
        iterations = settings.max_tool_iterations
        coding_iterations = settings.coding_max_tool_iterations or iterations
        self.spec_agent = SpecAgent(
            llm_provider, tools, rag_retriever, max_tool_iterations=iterations
        )
        self.coding_agent = CodingAgent(
            llm_provider, tools, rag_retriever, max_tool_iterations=coding_iterations
        )
        self.review_agent = ReviewAgent(
            llm_provider, tools, rag_retriever, max_tool_iterations=iterations
        )
        self._proxies: dict[str, TaskToolScope] = {}
        self._governed_tools: dict[str, dict[ToolActor, GovernedToolScope]] = {}
        self._task_dirs: dict[str, Path] = {}
        self._checkpointer = checkpointer or MemorySaver()
        self._graph = self._build_graph()

    async def run(
        self,
        task: Task,
        progress_callback: Any = None,
        *,
        resume: bool = False,
        cancellation_check: Any = None,
    ) -> dict[str, Any]:
        """Run one immutable task identity through the lifecycle."""
        logger.info("orchestrator_started", task_id=str(task.task_id))
        task_dir, repository_id, base_revision = self._task_identity(task)
        memory_scope = MemoryScope(
            repository_id=repository_id,
            revision=base_revision,
            task_id=task.task_id,
        )
        task = await self._with_memory_context(task, memory_scope)
        task = await self._with_verified_test_command(task, memory_scope)
        task_dir.mkdir(parents=True, exist_ok=True)
        identity_error = _workspace_identity_error(task_dir, base_revision)
        if identity_error:
            return _failed_result(identity_error)

        run = TaskRun(
            task_id=task.task_id,
            repository_id=repository_id,
            base_revision=base_revision,
            request=task.description,
            budgets=RunBudgets(
                deadline_seconds=self.settings.run_deadline_seconds,
                model_calls=self.settings.run_max_model_calls,
                tool_calls=self.settings.run_max_tool_calls,
                repair_attempts=self.settings.max_agent_retries,
            ),
        )
        run = run.transition_to(RunStatus.EXPLORING).transition_to(RunStatus.PLANNING)
        task_data = task.model_dump(mode="json")
        initial_state: OrchestratorState = {
            "task_data": task_data,
            "original_task_data": task_data,
            "run_data": run.model_dump(mode="json"),
            "plan": [],
            "agent_results": {},
            "baseline_snapshot": _workspace_snapshot(task_dir),
            "changed_files": [],
            "verification_evidence": [],
            "action_records": [],
            "acceptance_criteria": [],
            "spec": {},
            "artifact_digest": None,
            "retry_counts": {},
            "progress_history": [],
            "status": TaskStatus.PLANNING.value,
            "error": None,
            "final_output": None,
        }
        proxy = await self._task_scope(task_dir)
        task_key = str(task.task_id)
        self._proxies[task_key] = proxy
        profile_kwargs = {
            "max_calls": self.settings.tool_max_calls_per_agent,
            "max_writes": self.settings.tool_max_writes_per_agent,
            "max_commands": self.settings.tool_max_commands_per_agent,
            "max_output_bytes": self.settings.tool_max_output_bytes_per_agent,
            "max_single_output_bytes": self.settings.tool_max_single_output_bytes,
        }
        governed_scopes = {
            actor: GovernedToolScope(
                proxy,
                task.task_id,
                ToolProfile.for_actor(
                    actor,
                    **{
                        **profile_kwargs,
                        **(
                            {"max_commands": self._verifier_command_budget()}
                            if actor == ToolActor.VERIFIER
                            else {}
                        ),
                    },
                ),
                workspace_root=task_dir,
                approval_service=self.approvals,
            )
            for actor in (
                ToolActor.IMPLEMENTER,
                ToolActor.SPEC,
                ToolActor.SUPERVISOR_READ,
                ToolActor.VERIFIER,
            )
        }
        self._governed_tools[task_key] = governed_scopes
        self._task_dirs[task_key] = task_dir
        config = {"configurable": {"thread_id": task_key}}
        if resume:
            snapshot = await self._graph.aget_state(config)
            if not snapshot.values:
                raise ValueError("No durable checkpoint exists for this task")
            accumulated = dict(snapshot.values)
            graph_input: OrchestratorState | None = None
        else:
            accumulated = dict(initial_state)
            graph_input = initial_state

        try:
            if await _cancellation_requested(cancellation_check):
                raise OrchestrationCancelled("Task cancellation requested")
            async for chunk in self._graph.astream(
                graph_input, config=config, stream_mode="updates"
            ):
                for node_name, update in chunk.items():
                    _merge_update(accumulated, update)
                    await self._checkpoint_memory(
                        memory_scope, node_name, accumulated
                    )
                    await _emit_progress(progress_callback, task_key, node_name, accumulated)
                    if await _cancellation_requested(cancellation_check):
                        raise OrchestrationCancelled("Task cancellation requested")
        except (OrchestrationCancelled, asyncio.CancelledError):
            raise
        except Exception as exc:
            logger.exception("graph_stream_failed", task_id=task_key)
            usage = await self._finish_token_usage(task_key)
            metric_finish = getattr(self.llm, "finish_task_metrics", None)
            metrics = metric_finish(task_key) if callable(metric_finish) else {}
            failed = _failed_result(str(exc))
            failed["inference"] = {
                **usage.model_dump(),
                **(metrics if isinstance(metrics, dict) else {}),
            }
            return failed
        finally:
            self._proxies.pop(task_key, None)
            self._governed_tools.pop(task_key, None)
            self._task_dirs.pop(task_key, None)
            await proxy.close()

        tool_observations = [
            observation.model_dump(mode="json")
            for actor in sorted(governed_scopes, key=lambda item: item.value)
            for observation in governed_scopes[actor].observations
        ]
        token_usage = await self._finish_token_usage(task_key)
        metric_finish = getattr(self.llm, "finish_task_metrics", None)
        task_inference_metrics = metric_finish(task_key) if callable(metric_finish) else {}
        if not isinstance(task_inference_metrics, dict):
            task_inference_metrics = {}
        final_output = accumulated.get("final_output")
        if isinstance(final_output, dict):
            final_output = {
                **final_output,
                "retry_counts": accumulated.get("retry_counts", {}),
                "tool_observations": tool_observations,
                "inference": {
                    "token_budget": self.settings.llm_task_token_budget,
                    **token_usage.model_dump(),
                    **task_inference_metrics,
                },
            }
        result = {
            "status": accumulated.get("status", TaskStatus.BLOCKED.value),
            "agent_results": accumulated.get("agent_results", {}),
            "final_output": final_output,
            "error": accumulated.get("error"),
            "retry_counts": accumulated.get("retry_counts", {}),
            # Exposed for failure diagnosis: which gate failed, on which
            # attempt, against which artifact set.
            "progress_history": accumulated.get("progress_history", []),
            "run": accumulated.get("run_data"),
            "tool_observations": tool_observations,
            "inference": {
                "token_budget": self.settings.llm_task_token_budget,
                **token_usage.model_dump(),
                **task_inference_metrics,
            },
        }
        if self.memory and self.settings.memory_enabled:
            try:
                committed = await self.memory.commit_verified_run(
                    memory_scope, task, result
                )
                if not committed and result.get("status") == TaskStatus.COMPLETED.value:
                    # A completed run whose evidence memory refuses is a signal,
                    # not a no-op: it means the two contracts have drifted.
                    logger.warning(
                        "verified_memory_write_refused",
                        task_id=task_key,
                        reason="evidence did not satisfy the durable memory contract",
                    )
            except Exception as exc:
                logger.warning(
                    "memory_commit_failed", task_id=task_key, error=str(exc)
                )
            if result.get("status") == TaskStatus.COMPLETED.value:
                try:
                    await self.memory.finish(memory_scope)
                except Exception as exc:
                    logger.warning(
                        "working_memory_cleanup_failed",
                        task_id=task_key,
                        error=str(exc),
                    )
        return result

    async def has_checkpoint(self, task_id: str) -> bool:
        snapshot = await self._graph.aget_state(
            {"configurable": {"thread_id": task_id}}
        )
        return bool(snapshot.values)

    async def has_resumable_checkpoint(self, task_id: str) -> bool:
        """Return true only when a durable graph has unfinished nodes."""
        snapshot = await self._graph.aget_state(
            {"configurable": {"thread_id": task_id}}
        )
        return bool(snapshot.values and snapshot.next)

    async def _finish_token_usage(self, task_key: str) -> TokenUsageSnapshot:
        """Finalize real gateway accounting while keeping test doubles optional."""
        finish = getattr(getattr(self.llm, "token_ledger", None), "finish_task", None)
        if finish is None or not inspect.iscoroutinefunction(finish):
            return TokenUsageSnapshot()
        value = await finish(task_key)
        return value if isinstance(value, TokenUsageSnapshot) else TokenUsageSnapshot()

    async def _with_memory_context(
        self, task: Task, scope: MemoryScope
    ) -> Task:
        if self.memory and self.settings.memory_enabled:
            try:
                context = await self.memory.recall(scope, task.description)
                if context.rendered:
                    return task.model_copy(
                        update={
                            "metadata": {
                                **task.metadata,
                                "memory_context": context.rendered,
                            }
                        }
                    )
            except Exception as exc:
                logger.warning(
                    "memory_recall_failed",
                    task_id=str(task.task_id),
                    error=str(exc),
                )
            return task
        return task

    async def _with_verified_test_command(
        self, task: Task, scope: MemoryScope
    ) -> Task:
        """Reuse a previously verified test command for this exact snapshot.

        Memory is advisory, so the recalled command must still satisfy the same
        command policy the executor enforces before it is allowed to influence
        verification.
        """
        if not (self.memory and self.settings.memory_enabled):
            return task
        if scope.revision == "unversioned":
            return task
        try:
            command = await self.memory.verified_test_command(scope)
        except Exception as exc:
            logger.warning(
                "verified_test_command_lookup_failed",
                task_id=str(task.task_id),
                error=str(exc),
            )
            return task
        if not command:
            return task
        policy_error = command_policy_error(command)
        if policy_error:
            logger.warning(
                "recalled_test_command_rejected",
                task_id=str(task.task_id),
                reason=policy_error,
            )
            return task
        context = {
            **task.metadata.get("_agentforge", {}),
            "verified_test_command": command,
        }
        return task.model_copy(
            update={"metadata": {**task.metadata, "_agentforge": context}}
        )

    def _verifier_command_budget(self) -> int:
        """Size the verifier's command budget for every deterministic gate.

        The verifier capability now runs the static checks as well as the test
        command, once per coding attempt.  Without this, a late repair attempt
        would be refused for an exhausted command budget and report that instead
        of the real verification outcome.
        """
        attempts = self.settings.max_agent_retries + 1
        # Per attempt: compile check, optional lint check, security scan and one
        # test command.  Plus the specification gate's two observations.
        needed = attempts * 4 + 2
        return max(self.settings.tool_max_commands_per_agent, needed)

    def _budget_error(self, run: TaskRun, task_key: str) -> str | None:
        """Return why the run must stop, else None.

        ``RunBudgets`` is the run's declared contract, so it is checked at every
        node boundary rather than only when a provider happens to refuse.
        """
        budgets = run.budgets
        elapsed = (datetime.now(timezone.utc) - run.created_at).total_seconds()
        if elapsed > budgets.deadline_seconds:
            return (
                f"Run exceeded its {budgets.deadline_seconds}s deadline "
                f"after {int(elapsed)}s"
            )
        model_calls = self._model_calls(task_key)
        if model_calls > budgets.model_calls:
            return (
                f"Run exceeded its budget of {budgets.model_calls} model calls "
                f"({model_calls} observed)"
            )
        tool_calls = self._tool_calls(task_key)
        if tool_calls > budgets.tool_calls:
            return (
                f"Run exceeded its budget of {budgets.tool_calls} tool calls "
                f"({tool_calls} observed)"
            )
        return None

    def _model_calls(self, task_key: str) -> int:
        """Read observed provider calls, tolerating gateways without metrics."""
        snapshot = getattr(self.llm, "task_metrics_snapshot", None)
        if not callable(snapshot):
            return 0
        try:
            metrics = snapshot(task_key)
        except Exception:
            return 0
        if not isinstance(metrics, dict):
            return 0
        value = metrics.get("provider_calls", 0)
        return value if isinstance(value, int) else 0

    def _tool_calls(self, task_key: str) -> int:
        return sum(
            len(scope.observations)
            for scope in self._governed_tools.get(task_key, {}).values()
        )

    async def _checkpoint_memory(
        self,
        scope: MemoryScope,
        stage: str,
        state: dict[str, Any],
    ) -> None:
        if not (self.memory and self.settings.memory_enabled):
            return
        try:
            await self.memory.checkpoint(
                scope,
                stage=stage,
                task=state.get("original_task_data", {}),
                plan=state.get("plan", []),
                tool_results=state.get("agent_results", {}),
                repair_state=state.get("retry_counts", {}),
            )
        except Exception as exc:
            logger.warning(
                "working_memory_checkpoint_failed",
                task_id=str(scope.task_id),
                stage=stage,
                error=str(exc),
            )

    def _task_identity(self, task: Task) -> tuple[Path, str, str]:
        context = task.metadata.get("_agentforge", {})
        prefix = context.get("workspace_prefix", str(task.task_id))
        workspace_root = self.settings.workspace_dir.expanduser().resolve()
        task_dir = (workspace_root / prefix).resolve()
        try:
            task_dir.relative_to(workspace_root)
        except ValueError as exc:
            raise ValueError("Task workspace escapes the configured workspace root") from exc
        if context.get("workspace_mode") == "repository":
            selection = context.get("repository", {})
            repository_id = str(selection.get("repository_id") or "")
            base_revision = str(selection.get("base_revision") or "")
            if not repository_id or not re.fullmatch(r"[0-9a-f]{40}", base_revision):
                raise ValueError("Repository tasks require immutable repository identity")
            return task_dir, repository_id, base_revision
        return task_dir, f"scratch:{task.task_id}", "unversioned"

    async def _task_scope(self, task_dir: Path) -> TaskToolScope:
        if isinstance(self.tools, MCPClientManager):
            return await self.tools.create_filesystem_scope(task_dir)
        return TaskToolScope(ToolRegistry(str(task_dir)), task_dir)

    def _build_graph(self) -> Any:
        orch = self

        def task_from(state: OrchestratorState, *, original: bool = False) -> Task:
            key = "original_task_data" if original else "task_data"
            return Task(**state[key])

        def run_from(state: OrchestratorState) -> TaskRun:
            return TaskRun.model_validate(state["run_data"])

        def task_dir_for(task: Task) -> Path:
            return orch._task_dirs[str(task.task_id)]

        def gate_error(
            state: OrchestratorState, task: Task
        ) -> dict[str, Any] | None:
            """Refuse to enter a node on lost identity or an exhausted budget."""
            run = run_from(state)
            identity = _workspace_identity_error(
                task_dir_for(task), run.base_revision
            )
            if identity:
                return _failure_update(state, identity)
            budget = orch._budget_error(run, str(task.task_id))
            if budget:
                logger.warning(
                    "run_budget_exhausted",
                    task_id=str(task.task_id),
                    reason=budget,
                )
                return _halt_update(state, budget)
            return None

        async def planning(state: OrchestratorState) -> dict[str, Any]:
            task = task_from(state)
            halt = gate_error(state, task)
            if halt:
                return halt
            plan = await orch.planner.plan(task)
            if not plan:
                return _failure_update(state, "Planner produced no executable steps")
            run = run_from(state).model_copy(update={"current_plan_revision": 1})
            run = run.transition_to(RunStatus.EXECUTING)
            return {
                "plan": plan,
                "acceptance_criteria": [
                    item.model_dump(mode="json")
                    for item in _lifecycle_criteria(
                        task,
                        spec_enabled=orch.settings.spec_enabled,
                        security_enabled=orch.settings.security_scan_enabled,
                    )
                ],
                "run_data": run.model_dump(mode="json"),
                "status": TaskStatus.EXECUTING.value,
            }

        async def spec(state: OrchestratorState) -> dict[str, Any]:
            """Author one acceptance test and require it to fail before coding.

            This is what makes a completed run mean "the requested behavior is
            verified" instead of "no gate objected".  A task whose acceptance
            cannot be observed failing is blocked as underspecified rather than
            implemented on a guess.
            """
            task = task_from(state)
            task_dir = task_dir_for(task)
            halt = gate_error(state, task)
            if halt:
                return halt
            if not orch.settings.spec_enabled:
                return {
                    "spec": {"enabled": False, "reason": "disabled_by_configuration"},
                    "plan": _set_plan_status(
                        state.get("plan", []),
                        {WorkerType.SPEC: PlanStepStatus.SKIPPED},
                    ),
                }
            scopes = orch._governed_tools[str(task.task_id)]
            spec_tools = scopes[ToolActor.SPEC]
            verifier_tools = scopes[ToolActor.VERIFIER]
            observation_start = len(spec_tools.observations)
            before = _workspace_snapshot(task_dir)
            result = await _safe_run(orch.spec_agent, task, "spec", spec_tools)
            authored = _changed_files(before, _workspace_snapshot(task_dir))
            tool_observations = [
                item.model_dump(mode="json")
                for item in spec_tools.observations[observation_start:]
            ]
            blocked_reason = _spec_authoring_error(result, authored)
            command = ""
            observation: dict[str, Any] = {}
            if not blocked_reason:
                command = _spec_test_command(result, authored)
                observation = await _run_tests(
                    verifier_tools, command, orch.settings.spec_test_timeout_seconds
                )
                blocked_reason = _spec_failure_error(observation)
            spec_state = {
                "enabled": True,
                "test_path": result.get("test_path"),
                "test_command": command,
                "behavior": result.get("behavior"),
                "authored_paths": [item["path"] for item in authored],
                "authored_digests": {
                    item["path"]: item.get("after_sha256") for item in authored
                },
                "observed_exit_code": observation.get("exit_code"),
                "backend": observation.get("backend"),
                "underspecified": result.get("underspecified"),
                "error": blocked_reason,
            }
            if blocked_reason:
                return {
                    **_halt_update(state, blocked_reason),
                    "spec": spec_state,
                    "agent_results": {"spec": result},
                    "plan": _set_plan_status(
                        state.get("plan", []),
                        {WorkerType.SPEC: PlanStepStatus.FAILED},
                    ),
                }
            action = _action_record(
                task,
                state.get("plan", []),
                WorkerType.SPEC,
                request={"agent": "spec", "spec_command": command},
                success=True,
                # The action succeeded by observing a failure, so the test's own
                # non-zero exit code belongs in the observation data rather than
                # in the action's exit code.
                stdout=observation.get("stdout", ""),
                stderr=observation.get("stderr", ""),
                duration_ms=observation.get("duration_ms", 0),
                data={
                    "touched_paths": [item["path"] for item in authored],
                    "spec_exit_code": observation.get("exit_code"),
                    "backend": observation.get("backend"),
                    "tool_observations": tool_observations,
                },
            )
            evidence = VerificationEvidence(
                task_id=task.task_id,
                kind=EvidenceKind.SPEC,
                subject=command,
                result=EvidenceResult.PASSED,
                action_id=action.action_id,
                summary=(
                    "Acceptance test authored and observed failing before the change "
                    f"(exit {observation.get('exit_code')})"
                ),
            )
            return {
                "spec": spec_state,
                "agent_results": {"spec": result},
                "verification_evidence": [
                    *state.get("verification_evidence", []),
                    evidence.model_dump(mode="json"),
                ],
                "action_records": [
                    *state.get("action_records", []),
                    action.model_dump(mode="json"),
                ],
                "plan": _set_plan_status(
                    state.get("plan", []),
                    {WorkerType.SPEC: PlanStepStatus.SUCCEEDED},
                ),
            }

        async def coding(state: OrchestratorState) -> dict[str, Any]:
            task = task_from(state)
            task_dir = task_dir_for(task)
            halt = gate_error(state, task)
            if halt:
                return halt
            # The plan is deterministic, so dumping the typed model would spend
            # hundreds of tokens on invariant UUIDs in the most expensive prompt.
            plan_context = _plan_summary(state.get("plan", []))
            if state.get("coding_conversation"):
                # Continuing: the model already holds the brief, the plan and the
                # repository context.  Repeating them would waste the window and
                # bury the one thing that changed.
                coding_task = task.model_copy(
                    update={"description": _repair_turn(state)}
                )
            else:
                coding_task = task.model_copy(
                    update={
                        "description": (
                            f"{task.description}"
                            f"{_spec_contract(state)}"
                                f"\n\n## Typed Execution Plan\n{plan_context}"
                        )
                    }
                )
            proxy = orch._governed_tools[str(task.task_id)][ToolActor.IMPLEMENTER]
            tool_observation_start = len(proxy.observations)
            before_attempt = _workspace_snapshot(task_dir)
            result = await _safe_run(
                orch.coding_agent,
                coding_task,
                "coding",
                proxy,
                conversation=state.get("coding_conversation") or None,
            )
            coding_tool_observations = [
                item.model_dump(mode="json")
                for item in proxy.observations[tool_observation_start:]
            ]
            current = _workspace_snapshot(task_dir)
            attempt_changes = _changed_files(before_attempt, current)
            changes = _changed_files(state["baseline_snapshot"], current)
            conversation = result.pop("conversation", None)
            result = {
                **result,
                "observed_changes": changes,
                "attempt_changes": attempt_changes,
            }
            coding_action = _action_record(
                task,
                state.get("plan", []),
                WorkerType.IMPLEMENTER,
                request={"agent": "coding", "attempt": _coding_attempt(state)},
                success=not result.get("error") and bool(attempt_changes),
                data={
                    "changed_files": changes,
                    "touched_paths": [item["path"] for item in attempt_changes],
                    "tool_observations": coding_tool_observations,
                },
            )
            action_records = [
                *state.get("action_records", []),
                coding_action.model_dump(mode="json"),
            ]
            if result.get("error") or not attempt_changes or not changes:
                reason = (
                    result.get("error")
                    or "Coding produced no observed workspace change in this attempt"
                )
                # An empty or failed attempt is a gate that did not pass, not a
                # broken system: a model turn that returned prose instead of a
                # tool call is exactly what a bounded retry exists for.  Routing
                # decides whether budget remains.
                return {
                    "status": TaskStatus.EXECUTING.value,
                    "error": None,
                    "coding_failed": f"Coding failed: {reason}",
                    "progress_history": _record_progress(
                        state,
                        gate="coding",
                        digest=_artifact_digest(changes),
                        signature=_signature("coding", reason),
                    ),
                    "agent_results": {"coding": result},
                    "coding_conversation": conversation or state.get("coding_conversation", []),
                    "changed_files": changes,
                    "action_records": action_records,
                    "plan": _set_plan_status(
                        state.get("plan", []),
                        {WorkerType.IMPLEMENTER: PlanStepStatus.FAILED},
                    ),
                }
            if len(changes) > _MAX_CHANGED_FILES:
                return _failure_update(
                    state, f"Change set exceeds {_MAX_CHANGED_FILES} files"
                )
            return {
                "agent_results": {"coding": result},
                "coding_failed": "",
                "coding_conversation": conversation or state.get("coding_conversation", []),
                "changed_files": changes,
                "artifact_digest": _artifact_digest(changes),
                "action_records": action_records,
                "plan": _set_plan_status(
                    state.get("plan", []),
                    {WorkerType.IMPLEMENTER: PlanStepStatus.SUCCEEDED},
                ),
                "status": TaskStatus.EXECUTING.value,
            }

        async def checks(state: OrchestratorState) -> dict[str, Any]:
            """Run deterministic checks on the observed change set.

            These cost no model tokens, so they run before review: a file that
            does not compile must never consume a review or security call.
            """
            task = task_from(state)
            task_dir = task_dir_for(task)
            halt = gate_error(state, task)
            if halt:
                return halt
            before_changes = _changed_files(
                state["baseline_snapshot"], _workspace_snapshot(task_dir)
            )
            before_digest = _artifact_digest(before_changes)
            if before_digest != state.get("artifact_digest"):
                return _failure_update(state, "Artifacts changed before static checks")
            verifier_tools = orch._governed_tools[str(task.task_id)][ToolActor.VERIFIER]
            observation_start = len(verifier_tools.observations)
            commands, checked, skipped = _static_check_plan(
                state.get("changed_files", []), task_dir, orch.settings
            )
            observation = await _run_static_checks(
                verifier_tools, commands, orch.settings.static_check_timeout_seconds
            )
            # Disabled means absent: no scan, no evidence, no plan step.  A gate
            # that is switched off must not leave an UNKNOWN artefact behind that
            # reads like it was attempted and could not decide.
            security_enabled = orch.settings.security_scan_enabled
            security_commands: list[str] = []
            security_observation: dict[str, Any] = {}
            if security_enabled:
                security_commands = _security_scan_plan(checked, orch.settings)
                security_observation = await _run_static_checks(
                    verifier_tools,
                    security_commands,
                    orch.settings.static_check_timeout_seconds,
                )
                security_observation = _interpret_security_scan(
                    security_observation,
                    skip_reason=_security_skip_reason(
                        security_commands, checked, orch.settings
                    ),
                    checked=checked,
                    skipped=skipped,
                    blocking=orch.settings.security_scan_blocking,
                )
                if security_observation.get("infrastructure_error"):
                    return _halt_update(
                        state, str(security_observation["infrastructure_error"])
                    )
            tool_observations = [
                item.model_dump(mode="json")
                for item in verifier_tools.observations[observation_start:]
            ]
            after_changes = _changed_files(
                state["baseline_snapshot"], _workspace_snapshot(task_dir)
            )
            if _artifact_digest(after_changes) != before_digest:
                observation = {
                    **observation,
                    "success": False,
                    "error": "Static checks mutated deliverable files",
                    "exit_code": observation.get("exit_code") or 1,
                }
            tier = _risk_tier(state.get("changed_files", []), orch.settings)
            risk_reasons = _risk_reasons(state.get("changed_files", []), orch.settings)
            review_skipped = (
                orch.settings.risk_tiering_enabled
                and orch.settings.risk_skip_review_enabled
                and tier == _RISK_TRIVIAL
            )
            observation = {
                **observation,
                "checked_paths": checked,
                "skipped_paths": skipped,
                "skip_reason": _static_check_skip_reason(
                    commands, checked, orch.settings
                ),
            }
            security_action = None
            security_evidence = None
            if security_enabled:
                security_action = _action_record(
                    task,
                    state.get("plan", []),
                    WorkerType.SECURITY,
                    request={"agent": "security", "commands": security_commands},
                    success=security_observation["success"],
                    exit_code=security_observation.get("exit_code"),
                    stdout=security_observation.get("stdout", ""),
                    stderr=security_observation.get("stderr", ""),
                    duration_ms=security_observation.get("duration_ms", 0),
                    data={"backend": security_observation.get("backend")},
                )
                security_evidence = VerificationEvidence(
                    task_id=task.task_id,
                    kind=EvidenceKind.SECURITY,
                    subject=_static_check_subject(security_commands),
                    result=_security_result(security_observation),
                    action_id=security_action.action_id,
                    summary=_security_summary(security_observation, checked),
                )
            action = _action_record(
                task,
                state.get("plan", []),
                WorkerType.STATIC_CHECKER,
                request={
                    "agent": "checks",
                    "commands": commands,
                    "artifact_digest": before_digest,
                },
                success=observation["success"],
                exit_code=observation.get("exit_code"),
                stdout=observation.get("stdout", ""),
                stderr=observation.get("stderr", ""),
                timed_out=observation.get("timed_out", False),
                duration_ms=observation.get("duration_ms", 0),
                data={
                    "backend": observation.get("backend"),
                    "checked_paths": checked,
                    "skipped_paths": skipped,
                    "tool_observations": tool_observations,
                },
            )
            evidence = VerificationEvidence(
                task_id=task.task_id,
                kind=EvidenceKind.LINT,
                subject=_static_check_subject(commands),
                result=_static_check_result(observation),
                action_id=action.action_id,
                summary=_static_check_summary(observation, checked),
            )
            # Deterministic checks are verification, so the run enters VERIFYING
            # here.  That also keeps the repair edge legal: repair re-enters
            # EXECUTING, which is only reachable from a verifying/reviewing run.
            run = _enter_status(run_from(state), RunStatus.VERIFYING)
            statuses = {
                WorkerType.STATIC_CHECKER: (
                    PlanStepStatus.SUCCEEDED
                    if observation["success"]
                    else PlanStepStatus.FAILED
                )
            }
            results: dict[str, Any] = {"static_checks": observation}
            new_evidence = [evidence.model_dump(mode="json")]
            new_actions = [action.model_dump(mode="json")]
            if security_evidence is not None and security_action is not None:
                statuses[WorkerType.SECURITY] = (
                    PlanStepStatus.SUCCEEDED
                    if security_observation["success"]
                    else PlanStepStatus.FAILED
                )
                results["security"] = security_observation
                new_evidence.append(security_evidence.model_dump(mode="json"))
                new_actions.append(security_action.model_dump(mode="json"))
            update: dict[str, Any] = {
                "run_data": run.model_dump(mode="json"),
                "risk_tier": tier,
                "risk_reasons": risk_reasons,
                "review_skipped": review_skipped,
                "plan": _set_plan_status(state.get("plan", []), statuses),
                "agent_results": results,
                "verification_evidence": [
                    *state.get("verification_evidence", []),
                    *new_evidence,
                ],
                "action_records": [*state.get("action_records", []), *new_actions],
            }
            failed = observation if not observation["success"] else (
                security_observation
                if security_enabled and not security_observation["success"]
                else None
            )
            if failed is not None:
                update["progress_history"] = _record_progress(
                    state,
                    gate="checks",
                    digest=before_digest,
                    signature=_static_check_signature(failed),
                )
            return update

        async def review(state: OrchestratorState) -> dict[str, Any]:
            task = task_from(state)
            halt = gate_error(state, task)
            if halt:
                return halt
            current_changes = _changed_files(
                state["baseline_snapshot"], _workspace_snapshot(task_dir_for(task))
            )
            if _artifact_digest(current_changes) != state.get("artifact_digest"):
                return _failure_update(state, "Artifacts changed before code review")
            read_tools = orch._governed_tools[str(task.task_id)][
                ToolActor.SUPERVISOR_READ
            ]
            tool_observation_start = len(read_tools.observations)
            code_context = await _read_changed_context(
                read_tools,
                state.get("changed_files", []),
                task_dir_for(task),
                run_from(state).base_revision,
            )
            context_tool_observations = [
                item.model_dump(mode="json")
                for item in read_tools.observations[tool_observation_start:]
            ]
            if not code_context:
                return _failure_update(state, "No changed code was available for review")
            review_task = task.model_copy(
                update={"description": f"{task.description}\n\n{code_context}"}
            )
            review_result = await _safe_run(orch.review_agent, review_task, "review")
            reviewed_changes = _changed_files(
                state["baseline_snapshot"], _workspace_snapshot(task_dir_for(task))
            )
            if _artifact_digest(reviewed_changes) != state.get("artifact_digest"):
                return _failure_update(state, "Artifacts changed during code review")
            review_action = _action_record(
                task,
                state.get("plan", []),
                WorkerType.REVIEWER,
                request={"agent": "review", "artifact_digest": state["artifact_digest"]},
                # Action success means the reviewer produced a structured verdict.
                # Whether that verdict was an approval is evidence, not provenance.
                success=not review_result.get("error"),
                data={
                    "result": review_result,
                    "context_tool_observations": context_tool_observations,
                },
            )
            run = run_from(state).transition_to(RunStatus.REVIEWING)
            plan = _set_plan_status(
                state.get("plan", []),
                {
                    WorkerType.REVIEWER: (
                        PlanStepStatus.SUCCEEDED
                        if review_result.get("approved") is True
                        else PlanStepStatus.FAILED
                    )
                },
            )
            # Review is advisory: findings are carried as risks, never a veto.
            # Security is no longer a model opinion — a deterministic scanner
            # produces that evidence in the checks step.
            return {
                "run_data": run.model_dump(mode="json"),
                "plan": plan,
                "action_records": [
                    *state.get("action_records", []),
                    review_action.model_dump(mode="json"),
                ],
                "status": TaskStatus.REVIEWING.value,
                "agent_results": {"review": review_result},
            }

        async def test(state: OrchestratorState) -> dict[str, Any]:
            task = task_from(state)
            task_dir = task_dir_for(task)
            run = run_from(state)
            halt = gate_error(state, task)
            if halt:
                return halt
            before = _workspace_snapshot(task_dir)
            before_changes = _changed_files(state["baseline_snapshot"], before)
            before_digest = _artifact_digest(before_changes)
            if before_digest != state.get("artifact_digest"):
                return _failure_update(state, "Artifacts changed after review")
            verifier_tools = orch._governed_tools[str(task.task_id)][
                ToolActor.VERIFIER
            ]
            tool_observation_start = len(verifier_tools.observations)
            observation = await _run_tests(verifier_tools, _test_command(task))
            test_tool_observations = [
                item.model_dump(mode="json")
                for item in verifier_tools.observations[tool_observation_start:]
            ]
            if observation.get("success") is True and (
                observation.get("backend") != "docker"
                or not observation.get("image")
            ):
                observation = {
                    **observation,
                    "success": False,
                    "error": "Verification did not provide Docker image identity",
                }
            after = _workspace_snapshot(task_dir)
            after_changes = _changed_files(state["baseline_snapshot"], after)
            after_digest = _artifact_digest(after_changes)
            if before_digest != after_digest:
                observation = {
                    **observation,
                    "success": False,
                    "error": "Verification command mutated deliverable files",
                }
            observation["artifact_digest"] = after_digest
            spec_closure: dict[str, Any] | None = None
            if observation["success"] is True:
                tampering = _spec_tampering_error(state, after)
                if tampering:
                    return {
                        **_halt_update(state, tampering),
                        "agent_results": {"testing": {**observation, "error": tampering,
                                                      "success": False}},
                    }
                else:
                    spec_closure = await _close_spec_gate(
                        state, verifier_tools, orch.settings.spec_test_timeout_seconds
                    )
                    if spec_closure and spec_closure["error"]:
                        observation = {
                            **observation,
                            "success": False,
                            "error": spec_closure["error"],
                        }
            test_action = _action_record(
                task,
                state.get("plan", []),
                WorkerType.VERIFIER,
                request={
                    "command": observation["command"],
                    "artifact_digest": before_digest,
                },
                success=observation["success"],
                exit_code=observation.get("exit_code"),
                stdout=observation.get("stdout", ""),
                stderr=observation.get("stderr", ""),
                timed_out=observation.get("timed_out", False),
                duration_ms=observation.get("duration_ms", 0),
                data={
                    "backend": observation.get("backend"),
                    "tool_observations": test_tool_observations,
                },
            )
            evidence = VerificationEvidence(
                task_id=task.task_id,
                kind=EvidenceKind.TEST,
                subject=observation["command"],
                result=(
                    EvidenceResult.PASSED
                    if observation["success"]
                    else EvidenceResult.FAILED
                ),
                action_id=test_action.action_id,
                summary=_test_summary(observation),
            )
            # Review may have been skipped, in which case the run is already
            # verifying; re-entering a status is not a state change.
            run = _enter_status(run, RunStatus.VERIFYING)
            update: dict[str, Any] = {
                "run_data": run.model_dump(mode="json"),
                "plan": _set_plan_status(
                    state.get("plan", []),
                    {
                        WorkerType.VERIFIER: (
                            PlanStepStatus.SUCCEEDED
                            if observation["success"]
                            else PlanStepStatus.FAILED
                        )
                    },
                ),
                "agent_results": {"testing": observation},
                "verification_evidence": [
                    *state.get("verification_evidence", []),
                    evidence.model_dump(mode="json"),
                ],
                "action_records": [
                    *state.get("action_records", []),
                    test_action.model_dump(mode="json"),
                ],
                "changed_files": after_changes,
                "artifact_digest": after_digest,
            }
            if spec_closure and not spec_closure["error"]:
                closure_action = _action_record(
                    task,
                    state.get("plan", []),
                    WorkerType.SPEC,
                    request={
                        "agent": "spec_verified",
                        "spec_command": spec_closure["command"],
                    },
                    success=True,
                    exit_code=0,
                    stdout=spec_closure["observation"].get("stdout", ""),
                    duration_ms=spec_closure["observation"].get("duration_ms", 0),
                    data={"backend": spec_closure["observation"].get("backend")},
                )
                closure_evidence = VerificationEvidence(
                    task_id=task.task_id,
                    kind=EvidenceKind.SPEC,
                    subject=spec_closure["command"],
                    result=EvidenceResult.PASSED,
                    action_id=closure_action.action_id,
                    summary=(
                        "Acceptance test failed before the change and passes after it"
                    ),
                )
                update["action_records"] = [
                    *update["action_records"],
                    closure_action.model_dump(mode="json"),
                ]
                update["verification_evidence"] = [
                    *update["verification_evidence"],
                    closure_evidence.model_dump(mode="json"),
                ]
            if not observation["success"]:
                update["progress_history"] = _record_progress(
                    state,
                    gate="test",
                    digest=after_digest,
                    signature=_test_signature(observation),
                )
            return update

        async def repair(state: OrchestratorState) -> dict[str, Any]:
            original = task_from(state, original=True)
            retry_counts = dict(state.get("retry_counts", {}))
            retry_counts["coding"] = retry_counts.get("coding", 0) + 1
            feedback = _collect_feedback(state)
            continuing = bool(state.get("coding_conversation"))
            repair_task = original.model_copy(
                update={
                    "description": (
                        _repair_brief(feedback)
                        if continuing
                        else (
                            f"{original.description}\n\n"
                            "## Verified feedback from the previous attempt\n"
                            f"{feedback}\n\nRepair all blocking failures and rerun "
                            "relevant tests."
                        )
                    ),
                    "metadata": {
                        **original.metadata,
                        "is_retry": True,
                        "retry_count": retry_counts["coding"],
                    },
                }
            )
            # Repair is now reachable directly from an empty coding attempt, where
            # the run is already executing; re-entering a status is not a move.
            run = _enter_status(run_from(state), RunStatus.EXECUTING)
            return {
                "task_data": repair_task.model_dump(mode="json"),
                "run_data": run.model_dump(mode="json"),
                "coding_feedback": feedback,
                # Clear the gate slots this repair supersedes.  agent_results is
                # merged, so a stale failure would otherwise be collected again on
                # the next attempt and describe code that no longer exists.
                "agent_results": {
                    "testing": {},
                    "static_checks": {},
                    "review": {},
                    "security": {},
                },
                "retry_counts": retry_counts,
                "plan": _reset_plan_for_repair(
                    state.get("plan", []), retry_counts["coding"] + 1
                ),
                "status": TaskStatus.EXECUTING.value,
                "error": None,
            }

        async def blocked(state: OrchestratorState) -> dict[str, Any]:
            run = run_from(state)
            if run.status == RunStatus.FAILED:
                return {
                    "run_data": run.model_dump(mode="json"),
                    "status": TaskStatus.FAILED.value,
                    "error": state.get("error") or "The lifecycle failed",
                }
            if run.status != RunStatus.BLOCKED:
                run = run.transition_to(RunStatus.BLOCKED)
            return {
                "run_data": run.model_dump(mode="json"),
                "status": TaskStatus.BLOCKED.value,
                "error": state.get("error") or _blocked_reason(state),
            }

        async def finalize(state: OrchestratorState) -> dict[str, Any]:
            task = task_from(state)
            task_dir = task_dir_for(task)
            run = run_from(state)
            error = _workspace_identity_error(task_dir, run.base_revision)
            current_changes = _changed_files(
                state["baseline_snapshot"], _workspace_snapshot(task_dir)
            )
            current_digest = _artifact_digest(current_changes)
            if error or current_digest != state.get("artifact_digest"):
                return {
                    **_failure_update(
                        state, error or "Artifacts changed after verification"
                    ),
                }
            results = state.get("agent_results", {})
            testing = results.get("testing", {})
            static_checks = results.get("static_checks", {})
            security = results.get("security", {})
            # Hard gates only: deterministic checks, container-verified tests,
            # and the security scan when it is enabled.  A gate that never ran
            # is absent from this test rather than treated as a silent failure.
            if (
                testing.get("success") is not True
                or static_checks.get("success") is not True
                or _gate_failed(security)
            ):
                return _failure_update(state, "Completion evidence is incomplete")
            try:
                evidence, artifacts, criteria = _completion_records(
                    task, state, current_changes
                )
            except ValueError as exc:
                logger.error(
                    "completion_records_incomplete",
                    task_id=str(task.task_id),
                    error=str(exc),
                )
                return _failure_update(
                    state, f"Completion evidence is incomplete: {exc}"
                )
            risks = _advisory_risks(results)
            decision = TerminalDecision(
                task_id=task.task_id,
                status=RunStatus.COMPLETED,
                reason=(
                    "Observed changes passed deterministic checks and container tests"
                ),
                criteria=criteria,
                unresolved_risks=risks,
                artifact_ids=[item.artifact_id for item in artifacts],
                evidence_ids=[item.evidence_id for item in evidence],
            )
            run = run.transition_to(RunStatus.COMPLETED)
            final_output = _assemble_output(
                state,
                decision=decision,
                evidence=evidence,
                artifacts=artifacts,
                changed_files=current_changes,
            )
            return {
                "run_data": run.model_dump(mode="json"),
                "status": TaskStatus.COMPLETED.value,
                "error": None,
                "final_output": final_output,
            }

        def after_coding(state: OrchestratorState) -> str:
            if _state_halted(state):
                return _ROUTE_BLOCKED
            if state.get("coding_failed"):
                return _repair_or_block(state, orch.settings.max_agent_retries)
            return _ROUTE_CHECKS

        def after_planning(state: OrchestratorState) -> str:
            return _ROUTE_BLOCKED if _state_halted(state) else _ROUTE_SPEC

        def after_spec(state: OrchestratorState) -> str:
            return _ROUTE_BLOCKED if _state_halted(state) else "coding"

        def after_checks(state: OrchestratorState) -> str:
            if _state_halted(state):
                return _ROUTE_BLOCKED
            results = state.get("agent_results", {})
            if (
                results.get("static_checks", {}).get("success") is not True
                or _gate_failed(results.get("security"))
            ):
                return _repair_or_block(state, orch.settings.max_agent_retries)
            # A small, non-sensitive change skips advisory review: the gates that
            # decide completion are deterministic either way.  The decision was
            # recorded by the checks node so state and routing cannot disagree.
            if state.get("review_skipped"):
                return _ROUTE_TEST
            return _ROUTE_REVIEW

        def after_review(state: OrchestratorState) -> str:
            # Advisory review never diverts the lifecycle; only a halt does.
            # Deterministic verification decides whether the change is good.
            return _ROUTE_BLOCKED if _state_halted(state) else _ROUTE_TEST

        def after_test(state: OrchestratorState) -> str:
            if _state_halted(state):
                return _ROUTE_BLOCKED
            if state.get("agent_results", {}).get("testing", {}).get("success") is True:
                return _ROUTE_FINALIZE
            return _repair_or_block(state, orch.settings.max_agent_retries)

        builder: StateGraph = StateGraph(OrchestratorState)
        builder.add_node("planning", planning)
        builder.add_node("spec", spec)
        builder.add_node("coding", coding)
        builder.add_node("checks", checks)
        builder.add_node("review", review)
        builder.add_node("test", test)
        builder.add_node("repair", repair)
        builder.add_node("finalize", finalize)
        builder.add_node("blocked", blocked)
        builder.add_edge(START, "planning")
        builder.add_conditional_edges(
            "planning",
            after_planning,
            {_ROUTE_SPEC: "spec", _ROUTE_BLOCKED: "blocked"},
        )
        builder.add_conditional_edges(
            "spec",
            after_spec,
            {"coding": "coding", _ROUTE_BLOCKED: "blocked"},
        )
        builder.add_conditional_edges(
            "coding",
            after_coding,
            {
                _ROUTE_CHECKS: "checks",
                # An attempt that wrote nothing is retryable within budget.
                _ROUTE_REPAIR: "repair",
                _ROUTE_BLOCKED: "blocked",
            },
        )
        builder.add_conditional_edges(
            "checks",
            after_checks,
            {
                _ROUTE_REVIEW: "review",
                # A trivial change may go straight to deterministic verification.
                _ROUTE_TEST: "test",
                _ROUTE_REPAIR: "repair",
                _ROUTE_BLOCKED: "blocked",
            },
        )
        builder.add_conditional_edges(
            "review",
            after_review,
            # Advisory review cannot repair, so it has no repair edge.
            {_ROUTE_TEST: "test", _ROUTE_BLOCKED: "blocked"},
        )
        builder.add_conditional_edges(
            "test",
            after_test,
            {
                _ROUTE_FINALIZE: "finalize",
                _ROUTE_REPAIR: "repair",
                _ROUTE_BLOCKED: "blocked",
            },
        )
        builder.add_edge("repair", "coding")
        builder.add_edge("finalize", END)
        builder.add_edge("blocked", END)
        return builder.compile(checkpointer=self._checkpointer)


async def _safe_run(
    agent: Any,
    task: Task,
    label: str,
    tools: Any = None,
    conversation: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    try:
        kwargs: dict[str, Any] = {}
        if tools is not None:
            kwargs["tools"] = tools
        # Only passed when continuing, so agents and test doubles that do not
        # accept it are unaffected on a first attempt.
        if conversation:
            kwargs["conversation"] = conversation
        call = agent.run(task, **kwargs)
        return await asyncio.wait_for(call, timeout=_AGENT_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        result: dict[str, Any] = {
            "approved": False,
            "passed": False,
            "agent": label,
            "error": "timed out",
        }
        if label == "review":
            result["comments"] = [{"severity": "BLOCKER", "comment": "Review timed out"}]
        if label == "security":
            result["findings"] = [
                {"severity": "BLOCKER", "description": "Security review timed out"}
            ]
        return result
    except Exception as exc:
        logger.exception("agent_exception", agent=label)
        return {"error": str(exc), "agent": label}


def _workspace_snapshot(root: Path) -> dict[str, str]:
    snapshot: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(part in _SNAPSHOT_SKIP_PARTS for part in relative.parts):
            continue
        if path.is_symlink():
            payload = f"symlink:{path.readlink()}".encode()
            digest = hashlib.sha256(payload).hexdigest()
        else:
            digest = _file_sha256(path)
        snapshot[relative.as_posix()] = digest
    return snapshot


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _changed_files(
    baseline: dict[str, str], current: dict[str, str]
) -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = []
    for path in sorted(set(baseline) | set(current)):
        before, after = baseline.get(path), current.get(path)
        if before == after:
            continue
        operation = "created" if before is None else "deleted" if after is None else "modified"
        changes.append(
            {"path": path, "operation": operation, "before_sha256": before, "after_sha256": after}
        )
    return changes


def _artifact_digest(changes: list[dict[str, Any]]) -> str:
    encoded = json.dumps(changes, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _workspace_identity_error(root: Path, base_revision: str) -> str | None:
    if base_revision == "unversioned":
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"Could not verify repository identity: {exc}"
    if result.returncode != 0 or result.stdout.strip() != base_revision:
        return "Task worktree no longer matches the requested base revision"
    return None


async def _read_changed_context(
    tools: Any,
    changes: list[dict[str, Any]],
    task_dir: Path,
    base_revision: str,
) -> str:
    if not changes or len(changes) > _MAX_CHANGED_FILES:
        return ""
    parts = ["## Code Under Review"]
    total = 0
    for change in changes:
        if change["operation"] == "deleted":
            content = _deleted_content(task_dir, base_revision, change["path"])
            if content is None:
                return ""
            heading = f"### {change['path']} [deleted]"
        else:
            result = await tools.execute("read_file", {"file_path": change["path"]})
            if not result.success:
                return ""
            content = str(result.output or "")
            heading = f"### {change['path']} [{change['operation']}]"
        if total + len(content) > _MAX_REVIEW_CHARS:
            return ""
        total += len(content)
        parts.append(f"{heading}\n```\n{content}\n```")
    return "\n\n".join(parts) if len(parts) > 1 else ""


def _deleted_content(task_dir: Path, base_revision: str, path: str) -> str | None:
    if base_revision == "unversioned":
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(task_dir), "show", f"{base_revision}:{path}"],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


def _test_command(task: Task) -> str:
    """Choose the verification command, preferring evidence over guesswork.

    A command already verified against this exact snapshot wins, because it is
    known to exist and to have passed here before.  The repository's declared
    command is used unchanged when there is no verified one: substituting a
    default for a repository that uses another test runner would trade an honest
    policy denial for a meaningless pass.
    """
    context = task.metadata.get("_agentforge", {})
    verified = context.get("verified_test_command")
    if isinstance(verified, str) and verified.strip():
        return verified.strip()
    commands = context.get("repository_summary", {}).get("tests", {}).get("commands", [])
    if commands and isinstance(commands[0], str) and commands[0].strip():
        return commands[0].strip()
    return _DEFAULT_TEST_COMMAND


def _plan_summary(raw_plan: list[dict[str, Any]]) -> str:
    """Render the plan as the objectives it expresses, not as its identities."""
    lines = [
        f"- {item.get('worker')}: {item.get('objective')}"
        for item in raw_plan
        if item.get("objective")
    ]
    return "\n".join(lines)[:2_000]


def _repair_brief(feedback: str) -> str:
    return (
        "## Verified feedback from the previous attempt\n"
        f"{feedback}\n\n"
        "Repair all blocking failures. Keep every change you already made that "
        "was not implicated, do not weaken the acceptance test, and rerun the "
        "relevant tests."
    )


def _repair_turn(state: OrchestratorState) -> str:
    """The next turn of a continued coding conversation."""
    feedback = state.get("coding_feedback") or _collect_feedback(state)
    return _repair_brief(feedback)


def _risk_tier(changed_files: list[dict[str, Any]], settings: Settings) -> str:
    """Classify a change by blast radius, not by how it was produced.

    Tiering is deliberately structural — path markers and change size — so the
    routing decision is testable and cannot be talked out of by a model.
    """
    if not settings.risk_tiering_enabled:
        return _RISK_NORMAL
    reasons = _risk_reasons(changed_files, settings)
    if reasons:
        return _RISK_RISKY
    if len(changed_files) <= settings.risk_trivial_max_files:
        return _RISK_TRIVIAL
    return _RISK_NORMAL


def _path_tokens(path: str) -> set[str]:
    """Split a path into comparable tokens: segments, stems and word parts."""
    tokens: set[str] = set()
    for segment in path.lower().replace("\\", "/").split("/"):
        if not segment:
            continue
        tokens.add(segment)
        for part in re.split(r"[._\-]+", segment):
            if part:
                tokens.add(part)
    return tokens


def _sensitive_marker(path: str, settings: Settings) -> str | None:
    """Return the marker that makes *path* consequential, if any."""
    lowered = path.lower().replace("\\", "/")
    filename = lowered.rsplit("/", 1)[-1]
    for name in settings.risk_sensitive_filenames:
        if filename == name.lower():
            return name
    # Any dotenv file is configuration that can carry credentials.
    if filename == ".env" or filename.startswith(".env."):
        return ".env"
    tokens = _path_tokens(lowered)
    for marker in settings.risk_sensitive_path_markers:
        if marker.lower() in tokens:
            return marker
    return None


def _risk_reasons(
    changed_files: list[dict[str, Any]], settings: Settings
) -> list[str]:
    reasons: list[str] = []
    for change in changed_files:
        path = str(change.get("path", ""))
        marker = _sensitive_marker(path, settings)
        if marker:
            reasons.append(f"{path} matches sensitive marker '{marker}'")
        if change.get("operation") == "deleted":
            reasons.append(f"{path} was deleted")
    if len(changed_files) > settings.risk_review_max_files:
        reasons.append(
            f"{len(changed_files)} files changed, above the reviewed maximum of "
            f"{settings.risk_review_max_files}"
        )
    return reasons


def _spec_authoring_error(
    result: dict[str, Any], authored: list[dict[str, Any]]
) -> str | None:
    """Return why the specification step cannot proceed, else None."""
    if result.get("error"):
        return f"Specification step failed: {result['error']}"
    if result.get("underspecified"):
        return f"Task is underspecified: {result['underspecified']}"
    written = [
        item for item in authored if item.get("operation") in {"created", "modified"}
    ]
    if not written:
        return "Specification step produced no acceptance test"
    non_test = [item["path"] for item in written if not _looks_like_test(item["path"])]
    if non_test:
        # Writing production code here would let the "failing test" be satisfied
        # by the spec step itself, which destroys the value of the gate.
        return (
            "Specification step modified non-test files: " + ", ".join(sorted(non_test))
        )
    return None


def _looks_like_test(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return (
        name.startswith("test_")
        or name.endswith("_test.py")
        or "/tests/" in f"/{path}"
        or path.startswith("tests/")
    )


def _spec_test_command(
    result: dict[str, Any], authored: list[dict[str, Any]]
) -> str:
    """Choose a policy-allowed command that runs only the authored test."""
    paths = [
        item["path"]
        for item in authored
        if item.get("operation") in {"created", "modified"}
        and _SAFE_COMMAND_PATH.fullmatch(item["path"])
    ]
    target = str(result.get("test_path") or "").strip()
    if target not in paths:
        target = paths[0] if paths else ""
    candidate = str(result.get("test_command") or "").strip()
    # The command must actually name the authored test.  A whole-suite command
    # would let an unrelated pre-existing failure satisfy the gate.
    if (
        candidate
        and command_policy_error(candidate) is None
        and paths
        and any(token in paths for token in shlex.split(candidate))
    ):
        return candidate
    return (
        shlex.join(["python", "-m", "pytest", "-q", target])
        if target
        else _DEFAULT_TEST_COMMAND
    )


def _spec_failure_error(observation: dict[str, Any]) -> str | None:
    """Require a trustworthy observation that the acceptance test fails.

    A command that never really ran is not evidence of a failing test, so a
    missing container backend is treated as a blocked run rather than as the
    failure the gate is looking for.
    """
    if observation.get("backend") != "docker" or not observation.get("image"):
        return (
            "Acceptance test did not run in the restricted container: "
            f"{observation.get('error') or 'no container evidence'}"
        )
    if observation.get("timed_out"):
        return "Acceptance test timed out instead of failing"
    exit_code = observation.get("exit_code")
    if not isinstance(exit_code, int):
        return "Acceptance test produced no exit code"
    if exit_code == 0:
        return (
            "Acceptance test already passes before any change: the behavior may "
            "already exist, or the test does not capture the request"
        )
    return None


def _spec_tampering_error(
    state: OrchestratorState, snapshot: dict[str, str]
) -> str | None:
    """Refuse a run whose acceptance test was removed or rewritten.

    Without this, the implementer could delete the test that defines the request
    and still satisfy every other gate, which is the exact false completion the
    specification gate exists to prevent.
    """
    spec_state = state.get("spec", {})
    if not spec_state.get("enabled"):
        return None
    digests = spec_state.get("authored_digests") or {}
    missing = [path for path in digests if path not in snapshot]
    if missing:
        return (
            "The acceptance test was deleted after it was authored: "
            + ", ".join(sorted(missing))
        )
    altered = [
        path
        for path, digest in digests.items()
        if digest and snapshot.get(path) != digest
    ]
    if altered:
        return (
            "The acceptance test was modified after it was authored: "
            + ", ".join(sorted(altered))
        )
    return None


async def _close_spec_gate(
    state: OrchestratorState, tools: Any, timeout: int
) -> dict[str, Any] | None:
    """Re-run the acceptance test and require it to pass now.

    The gate only means something as a pair of observations: failing before the
    change, passing after it.  The repository's own command may not cover the
    authored test, so it is run explicitly.
    """
    spec_state = state.get("spec", {})
    command = str(spec_state.get("test_command") or "")
    if not spec_state.get("enabled") or not command:
        return None
    observation = await _run_tests(tools, command, timeout)
    if observation.get("backend") != "docker" or not observation.get("image"):
        return {
            "command": command,
            "observation": observation,
            "error": (
                "Acceptance test could not be re-run in the restricted container: "
                f"{observation.get('error') or 'no container evidence'}"
            ),
        }
    if observation.get("success") is not True:
        return {
            "command": command,
            "observation": observation,
            "error": (
                "The acceptance test still fails after the change "
                f"(exit {observation.get('exit_code')})"
            ),
        }
    return {"command": command, "observation": observation, "error": None}


def _spec_contract(state: OrchestratorState) -> str:
    spec_state = state.get("spec", {})
    if not spec_state.get("enabled") or not spec_state.get("test_command"):
        return ""
    lines = [
        "\n\n## Required Behavior (must become true)",
        spec_state.get("behavior") or "See the acceptance test below.",
        "",
        "## Acceptance Test (already written — do not weaken or delete it)",
        f"- test: {spec_state.get('test_path') or 'see authored paths'}",
        f"- command: {spec_state['test_command']}",
    ]
    return "\n".join(lines)


def _gate_failed(outcome: dict[str, Any] | None) -> bool:
    """True only when a gate ran and did not pass.

    An absent gate is not a failure: a disabled scan records nothing, and reading
    a missing result as ``success is not True`` would route every run to repair.
    """
    return bool(outcome) and outcome.get("success") is not True


def _security_scan_plan(checked: list[str], settings: Settings) -> list[str]:
    """Build the deterministic security command for the changed files.

    Scoped to what the change touched, so a repository's pre-existing findings
    cannot block an unrelated change.  Only medium severity and above, and B101
    is skipped because ``assert`` in tests is not a finding.
    """
    if not settings.security_scan_enabled or not checked:
        return []
    # --ignore-nosec: the scanned files are written by the agent this gate
    # constrains, so an inline "# nosec" would let it silence its own finding.
    # -i raises the confidence floor, which removes most false stops.
    severity = shlex.join(
        ["bandit", "-q", "-ll", "-i", "--ignore-nosec", "--skip", "B101", *checked]
    )
    # Hardcoded credentials are LOW severity in bandit's model but were the
    # first thing the deleted reviewer looked for, so they get their own pass.
    secrets = shlex.join(
        ["bandit", "-q", "--ignore-nosec", "-t", "B105,B106,B107", *checked]
    )
    commands = [severity, secrets]
    for command in commands:
        if command_policy_error(command):
            logger.warning("security_scan_command_rejected", command=command[:80])
            return []
    return commands


# bandit exits 0 for a clean scan and 1 when it reports a finding.  Anything else
# is the scanner failing to run, which must never be reported as a vulnerability.
_BANDIT_FINDING_EXIT_CODES = {0, 1}


def _interpret_security_scan(
    observation: dict[str, Any],
    *,
    skip_reason: str | None,
    checked: list[str],
    skipped: list[str],
    blocking: bool,
) -> dict[str, Any]:
    """Turn a scanner run into evidence, distinguishing a finding from a fault."""
    result = {
        **observation,
        "skip_reason": skip_reason,
        "checked_paths": checked,
        "skipped_paths": skipped,
        "infrastructure_error": None,
    }
    exit_code = observation.get("exit_code")
    if skip_reason or not observation.get("commands"):
        return result
    if observation.get("timed_out"):
        result["infrastructure_error"] = "The security scan timed out"
        return result
    if exit_code not in _BANDIT_FINDING_EXIT_CODES:
        # Usage error, missing binary, stale executor image: blaming the code
        # would send the implementer chasing a vulnerability that is not there.
        detail = (observation.get("stderr") or observation.get("error") or "").strip()
        result["infrastructure_error"] = (
            f"The security scanner could not run (exit {exit_code}): "
            f"{detail[:300] or 'no diagnostic output'}"
        )
        return result
    if exit_code == 1 and not blocking:
        # Reported, not enforced.  Evidence must say findings exist rather than
        # claiming a clean scan just because the gate was told not to fail.
        result["success"] = True
        result["reported_findings"] = True
    return result


def _security_skip_reason(
    commands: list[str], checked: list[str], settings: Settings
) -> str | None:
    if commands:
        return None
    if not settings.security_scan_enabled:
        return "disabled_by_configuration"
    if not checked:
        return "no_changed_python_artifacts"
    return "no_allowed_command"


def _security_summary(observation: dict[str, Any], checked: list[str]) -> str:
    if observation["success"]:
        reason = observation.get("skip_reason")
        if reason:
            return f"No security scan ran: {reason}"
        if observation.get("reported_findings"):
            return (
                "Security scan reported findings; the gate is configured not to "
                "block on them"
            )
        skipped = observation.get("skipped_paths") or []
        scanned = f"Security scan found no finding in {len(checked)} files"
        if skipped:
            return f"{scanned}; {len(skipped)} changed files were not scanned"
        return scanned
    return str(
        observation.get("error")
        or f"{observation.get('failed_command')} exited {observation.get('exit_code')}"
    )


def _changed_python_paths(
    changed_files: list[dict[str, Any]], settings: Settings
) -> tuple[list[str], list[str]]:
    """Return the changed Python files a container command may name.

    Shared by both deterministic gates so disabling one cannot silently disable
    the other, and so both report the same skipped paths.
    """
    candidates = [
        str(change.get("path", ""))
        for change in changed_files
        if change.get("operation") != "deleted"
        and str(change.get("path", "")).endswith(".py")
    ]
    checked: list[str] = []
    skipped: list[str] = []
    for path in candidates:
        if not _SAFE_COMMAND_PATH.fullmatch(path):
            skipped.append(path)
        elif len(checked) >= settings.static_check_max_paths:
            skipped.append(path)
        else:
            checked.append(path)
    return checked, skipped


def _static_check_plan(
    changed_files: list[dict[str, Any]], task_dir: Path, settings: Settings
) -> tuple[list[str], list[str], list[str]]:
    """Build deterministic check commands for the observed change set.

    Only files the agent actually changed are checked, so a repository's
    pre-existing violations never block an unrelated change.  Paths that cannot
    be expressed unambiguously in a shell-free command are reported as skipped
    rather than silently dropped.
    """
    checked, skipped = _changed_python_paths(changed_files, settings)
    if not settings.static_check_enabled:
        return [], checked, skipped
    if not checked:
        return [], checked, skipped
    commands = [shlex.join(["python", "-m", "compileall", "-q", *checked])]
    if settings.static_check_lint_enabled and _ruff_configured(task_dir):
        commands.append(
            shlex.join(["ruff", "check", "--no-cache", "--force-exclude", *checked])
        )
    allowed: list[str] = []
    for command in commands:
        policy_error = command_policy_error(command)
        if policy_error:
            logger.warning(
                "static_check_command_rejected",
                command=command.split(" ", 1)[0],
                reason=policy_error,
            )
            continue
        allowed.append(command)
    return allowed, checked, skipped


def _ruff_configured(task_dir: Path) -> bool:
    """Lint only when the repository itself opts into ruff."""
    if any((task_dir / name).is_file() for name in _RUFF_CONFIG_FILES):
        return True
    pyproject = task_dir / "pyproject.toml"
    try:
        return "[tool.ruff" in pyproject.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


async def _run_static_checks(
    tools: Any, commands: list[str], timeout: int
) -> dict[str, Any]:
    """Run each check in the restricted executor, stopping at the first failure."""
    results: list[dict[str, Any]] = []
    duration_ms = 0
    for command in commands:
        result = await tools.execute(
            "run_command", {"command": command, "timeout": timeout}
        )
        output = result.output if isinstance(result.output, dict) else {}
        exit_code = output.get("exit_code")
        timed_out = bool(output.get("timed_out", False))
        backend = output.get("backend")
        image = output.get("image")
        success = (
            result.success is True
            and exit_code == 0
            and not timed_out
            and backend == "docker"
            and isinstance(image, str)
            and bool(image)
        )
        duration_ms += int(output.get("duration_ms", 0) or 0)
        results.append(
            {
                "command": command,
                "success": success,
                "exit_code": exit_code,
                "timed_out": timed_out,
                "stdout": str(output.get("stdout", ""))[:8_000],
                "stderr": str(output.get("stderr", ""))[:8_000],
                "error": result.error or output.get("error"),
                "backend": backend,
                "image": image,
            }
        )
        if not success:
            break
    if not commands:
        return {
            "commands": [],
            "results": [],
            "success": True,
            "exit_code": None,
            "stdout": "",
            "stderr": "",
            "timed_out": False,
            "error": None,
            "backend": None,
            "duration_ms": 0,
            "failed_command": None,
        }
    last = results[-1]
    return {
        "commands": commands,
        "results": results,
        "success": all(item["success"] for item in results),
        "exit_code": last["exit_code"],
        "stdout": last["stdout"],
        "stderr": last["stderr"],
        "timed_out": last["timed_out"],
        "error": last["error"],
        "backend": last["backend"],
        "duration_ms": duration_ms,
        "failed_command": None if last["success"] else last["command"],
    }


def _static_check_skip_reason(
    commands: list[str], checked: list[str], settings: Settings
) -> str | None:
    """Name why nothing ran, so a vacuous pass is never read as a real one."""
    if commands:
        return None
    if not settings.static_check_enabled:
        return "disabled_by_configuration"
    if not checked:
        return "no_changed_python_artifacts"
    return "no_allowed_command"


def _security_result(observation: dict[str, Any]) -> EvidenceResult:
    """A reported-but-unenforced finding is unknown, never passed."""
    if observation.get("reported_findings") or observation.get("skipped_paths"):
        return EvidenceResult.UNKNOWN
    return _static_check_result(observation)


def _static_check_result(observation: dict[str, Any]) -> EvidenceResult:
    """A gate that executed nothing is unknown, never passed.

    Reporting "the changed Python artifacts pass deterministic checks" when no
    command ran would overstate the evidence.
    """
    if not observation["success"]:
        return EvidenceResult.FAILED
    if observation.get("skip_reason"):
        return EvidenceResult.UNKNOWN
    return EvidenceResult.PASSED


def _static_check_subject(commands: list[str]) -> str:
    return " && ".join(commands)[:500] if commands else "no-static-check-command"


def _static_check_summary(observation: dict[str, Any], checked: list[str]) -> str:
    if observation["success"]:
        reason = observation.get("skip_reason")
        if reason:
            return f"No deterministic checks ran: {reason}"
        return f"Deterministic checks passed for {len(checked)} changed Python files"
    return str(
        observation.get("error")
        or f"{observation.get('failed_command')} exited {observation.get('exit_code')}"
    )


def _static_check_signature(observation: dict[str, Any]) -> str:
    return _signature(
        "checks",
        str(observation.get("failed_command") or ""),
        str(observation.get("exit_code")),
        observation.get("stderr", "") or observation.get("stdout", ""),
    )


def _test_signature(observation: dict[str, Any]) -> str:
    return _signature(
        "test",
        str(observation.get("command") or ""),
        str(observation.get("exit_code")),
        f"{observation.get('failed', 0)}:{observation.get('errors', 0)}",
        (observation.get("stdout", "") + observation.get("stderr", ""))[-2_000:],
    )


def _signature(*parts: str) -> str:
    """Hash the identity of a failure so repeats are comparable, not verbose."""
    payload = "\0".join(part.strip() for part in parts)
    return hashlib.sha256(payload.encode()).hexdigest()


def _record_progress(
    state: OrchestratorState,
    *,
    gate: str,
    digest: str | None,
    signature: str,
) -> list[dict[str, Any]]:
    return [
        *state.get("progress_history", []),
        {
            "gate": gate,
            "attempt": _coding_attempt(state),
            "digest": digest,
            "signature": signature,
        },
    ]


def _stalled(history: list[dict[str, Any]]) -> bool:
    """True when the newest failure repeats an earlier identical failure.

    An identical artifact digest plus an identical failure signature means the
    previous repair changed nothing that mattered, so further attempts would only
    spend budget.
    """
    if len(history) < 2:
        return False
    latest = (history[-1].get("digest"), history[-1].get("signature"))
    return any(
        (item.get("digest"), item.get("signature")) == latest for item in history[:-1]
    )


def _blocked_reason(state: OrchestratorState) -> str:
    history = state.get("progress_history", [])
    if _stalled(history):
        return (
            f"Repair made no progress: the {history[-1].get('gate')} gate produced an "
            "identical failure against an identical artifact set"
        )
    if state.get("coding_failed"):
        return str(state["coding_failed"])
    results = state.get("agent_results", {})
    for gate, label in (
        ("testing", "Verification"),
        ("static_checks", "Static check"),
        ("security", "Security scan"),
    ):
        outcome = results.get(gate, {})
        if outcome and outcome.get("success") is not True:
            detail = outcome.get("error") or f"exit {outcome.get('exit_code')}"
            return f"{label} failed: {detail}"
    return "A required lifecycle gate did not pass"


async def _run_tests(tools: Any, command: str, timeout: int = 120) -> dict[str, Any]:
    result = await tools.execute(
        "run_command", {"command": command, "timeout": timeout}
    )
    output = result.output if isinstance(result.output, dict) else {}
    exit_code = output.get("exit_code")
    timed_out = bool(output.get("timed_out", False))
    backend = output.get("backend")
    image = output.get("image")
    success = (
        result.success is True
        and exit_code == 0
        and not timed_out
        and backend == "docker"
        and isinstance(image, str)
        and bool(image)
    )
    stdout = str(output.get("stdout", ""))[:12_000]
    stderr = str(output.get("stderr", ""))[:12_000]
    return {
        "command": command,
        "success": success,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "stdout": stdout,
        "stderr": stderr,
        "error": result.error or output.get("error"),
        "passed": _count(r"(\d+) passed", stdout + stderr),
        "failed": _count(r"(\d+) failed", stdout + stderr),
        "errors": _count(r"(\d+) errors?", stdout + stderr),
        "backend": backend,
        "container_id": output.get("container_id"),
        "image": output.get("image"),
        "image_id": output.get("image_id"),
        "duration_ms": int(output.get("duration_ms", 0) or 0),
    }


def _count(pattern: str, text: str) -> int:
    match = re.search(pattern, text)
    return int(match.group(1)) if match else 0


def _test_summary(observation: dict[str, Any]) -> str:
    if observation["success"]:
        return f"Command exited 0 with {observation.get('passed', 0)} passing tests"
    return str(observation.get("error") or f"Command exited {observation.get('exit_code')}")


def _repair_or_block(state: OrchestratorState, maximum: int) -> str:
    if _stalled(state.get("progress_history", [])):
        return _ROUTE_BLOCKED
    retries = state.get("retry_counts", {}).get("coding", 0)
    if retries >= maximum:
        return _ROUTE_BLOCKED
    return _ROUTE_REPAIR


def _collect_feedback(state: OrchestratorState) -> str:
    results = state.get("agent_results", {})
    lines: list[str] = []
    coding_failure = state.get("coding_failed")
    if coding_failure:
        lines.append(
            f"{coding_failure}. You must actually call write_file with the full "
            "file content; describing the change is not a change."
        )
    security = results.get("security", {})
    if security and security.get("success") is not True:
        lines.append(
            "Security scan failed: "
            f"{security.get('failed_command')} (exit={security.get('exit_code')})\n"
            f"{security.get('stdout', '')[-2_000:]}\n"
            f"{security.get('stderr', '')[-1_000:]}"
        )
    static_checks = results.get("static_checks", {})
    if static_checks and static_checks.get("success") is not True:
        lines.append(
            "Deterministic check failed: "
            f"{static_checks.get('failed_command')} "
            f"(exit={static_checks.get('exit_code')})\n"
            f"{static_checks.get('stdout', '')[-2_000:]}\n"
            f"{static_checks.get('stderr', '')[-2_000:]}"
        )
    review = results.get("review", {})
    for comment in review.get("comments", [])[:10]:
        if comment.get("severity", "").upper() in {"BLOCKER", "MAJOR"}:
            lines.append(f"Review: {comment.get('comment') or comment.get('message', '')}")
    testing = results.get("testing", {})
    if testing and testing.get("success") is not True:
        lines.append(
            "Test command failed: "
            f"{testing.get('command')} (exit={testing.get('exit_code')})\n"
            f"{testing.get('stdout', '')[-4000:]}\n{testing.get('stderr', '')[-4000:]}"
        )
    return "\n".join(lines) or "A required gate failed without structured details."


def _completion_records(
    task: Task, state: OrchestratorState, changes: list[dict[str, Any]]
) -> tuple[list[VerificationEvidence], list[ArtifactChange], list[CriterionOutcome]]:
    actions = [ActionRecord.model_validate(item) for item in state["action_records"]]
    digest = state.get("artifact_digest")
    review_action = _optional_action(actions, "agent", "review", digest=digest)
    # Fail closed if the deterministic gates have no recorded successful action.
    _latest_action(actions, "command", state["agent_results"]["testing"]["command"])
    _latest_action(actions, "agent", "checks")
    acceptance = [
        AcceptanceCriterion.model_validate(item)
        for item in state["acceptance_criteria"]
    ]
    acceptance_ids = {criterion.criterion_id for criterion in acceptance}
    by_name: dict[str, VerificationEvidence] = {}
    if _criterion_id(task.task_id, "spec") in acceptance_ids:
        # Fail closed if the specification gate was contracted but left no
        # recorded successful action.
        _latest_action(actions, "agent", "spec")
        by_name["spec"] = _passed_evidence_of_kind(state, EvidenceKind.SPEC)
    if _criterion_id(task.task_id, "security") in acceptance_ids:
        # Same fail-closed rule: contracted means an action must exist for it.
        _latest_action(actions, "agent", "security")
        by_name["security"] = _passed_evidence_of_kind(state, EvidenceKind.SECURITY)
    by_name |= {
        "artifact": VerificationEvidence(
            task_id=task.task_id,
            kind=EvidenceKind.ARTIFACT,
            subject=state["artifact_digest"] or "artifact-manifest",
            result=EvidenceResult.PASSED,
            action_id=_artifact_action(actions, changes[0]["path"]).action_id,
            summary=f"Observed {len(changes)} changed files",
        ),
        "static_check": _passed_evidence_of_kind(state, EvidenceKind.LINT),
        # Advisory evidence records what the reviewer actually said, including a
        # negative verdict.  Recording only approvals would make the evidence
        # graph unable to represent a completed-with-risks run.
        "review": _advisory_evidence(
            task,
            EvidenceKind.REVIEW,
            "code-review",
            review_action,
            passed=state["agent_results"].get("review", {}).get("approved") is True,
            passed_summary="Code review approved",
            failed_summary="Code review raised findings; recorded as unresolved risk",
            absent_summary=_advisory_absent_summary(state, "Code review"),
        ),
        "test": _passed_evidence_of_kind(state, EvidenceKind.TEST),
    }
    artifacts = [
        ArtifactChange(
            task_id=task.task_id,
            path=item["path"],
            operation=ArtifactOperation(item["operation"]),
            before_sha256=item.get("before_sha256"),
            after_sha256=item.get("after_sha256"),
            produced_by_action_id=_artifact_action(actions, item["path"]).action_id,
        )
        for item in changes
    ]
    # Criteria are matched to evidence by their deterministic identity, never by
    # list position, so adding a lifecycle gate cannot silently mis-attribute
    # evidence to the wrong criterion.
    expected = {_criterion_id(task.task_id, name): name for name in by_name}
    if acceptance_ids != set(expected):
        raise ValueError("Lifecycle criteria do not match completion evidence")
    criteria = [
        CriterionOutcome(
            criterion_id=criterion.criterion_id,
            required=_effective_required(
                criterion, by_name[expected[criterion.criterion_id]]
            ),
            status=_criterion_status(
                by_name[expected[criterion.criterion_id]]
            ),
            evidence_ids=[by_name[expected[criterion.criterion_id]].evidence_id],
        )
        for criterion in acceptance
    ]
    evidence = [by_name[expected[criterion.criterion_id]] for criterion in acceptance]
    return evidence, artifacts, criteria


def _advisory_evidence(
    task: Task,
    kind: EvidenceKind,
    subject: str,
    action: ActionRecord | None,
    *,
    passed: bool,
    passed_summary: str,
    failed_summary: str,
    absent_summary: str,
) -> VerificationEvidence:
    """Record what an advisory step concluded, including "it never concluded".

    An advisory step that timed out is strictly less severe than one that
    reported findings, so it must not be able to fail the whole run.
    """
    if action is None:
        return VerificationEvidence(
            task_id=task.task_id,
            kind=kind,
            subject=subject,
            result=EvidenceResult.UNKNOWN,
            action_id=uuid5(NAMESPACE_URL, f"{task.task_id}:advisory:{kind.value}"),
            summary=absent_summary,
        )
    return VerificationEvidence(
        task_id=task.task_id,
        kind=kind,
        subject=subject,
        result=EvidenceResult.PASSED if passed else EvidenceResult.FAILED,
        action_id=action.action_id,
        summary=passed_summary if passed else failed_summary,
    )


def _effective_required(
    criterion: AcceptanceCriterion, evidence: VerificationEvidence
) -> bool:
    """Downgrade a criterion whose gate could not apply to this change.

    A required criterion must be verified for a run to complete.  A deterministic
    gate with nothing to inspect has produced no verdict, so reporting it as
    required-and-verified would overstate the evidence and reporting it as
    required-and-unknown would block changes it does not apply to.  It is
    recorded as unknown and not required, alongside an unresolved risk.
    """
    if evidence.result == EvidenceResult.UNKNOWN:
        return False
    return criterion.required


def _advisory_absent_summary(state: OrchestratorState, label: str) -> str:
    """Say why an advisory step produced no verdict: skipped or interrupted.

    Keyed on the recorded routing decision, not on the tier: a trivial change
    whose review ran and errored must not be reported as skipped.
    """
    if state.get("review_skipped"):
        return f"{label} was not run: the change was classified trivial"
    return f"{label} did not complete; no verdict was recorded"


def _criterion_status(evidence: VerificationEvidence) -> CriterionStatus:
    return {
        EvidenceResult.PASSED: CriterionStatus.VERIFIED,
        EvidenceResult.FAILED: CriterionStatus.FAILED,
        EvidenceResult.UNKNOWN: CriterionStatus.UNKNOWN,
    }[evidence.result]


def _optional_action(
    actions: list[ActionRecord],
    request_key: str,
    request_value: Any,
    *,
    digest: str | None = None,
) -> ActionRecord | None:
    """Return the newest successful matching action for this artifact set.

    Scoped by artifact digest so a later attempt cannot inherit an earlier
    attempt's verdict about code that has since changed.
    """
    for action in reversed(actions):
        if action.request.get(request_key) != request_value:
            continue
        if digest is not None and action.request.get("artifact_digest") != digest:
            continue
        if action.observation and action.observation.success:
            return action
    return None


def _advisory_risks(results: dict[str, Any]) -> list[UnresolvedRisk]:
    """Carry advisory findings into the terminal decision instead of dropping them.

    A run may complete with deterministic evidence while a reviewer still had
    something to say.  Silently discarding that would make the result look
    cleaner than it is.
    """
    risks: list[UnresolvedRisk] = []
    for gate, label in (
        ("static_checks", "deterministic static check"),
        ("security", "security scan"),
    ):
        outcome = results.get(gate, {})
        skip_reason = outcome.get("skip_reason")
        if skip_reason:
            risks.append(
                UnresolvedRisk(
                    description=f"No {label} ran: {skip_reason}", blocking=False
                )
            )
        if outcome.get("reported_findings"):
            risks.append(
                UnresolvedRisk(
                    description=(
                        "The security scan reported findings and is configured "
                        "not to block"
                    ),
                    blocking=False,
                )
            )
        unscanned = outcome.get("skipped_paths") or []
        if unscanned and gate == "security":
            risks.append(
                UnresolvedRisk(
                    description=(
                        f"{len(unscanned)} changed files were not security "
                        f"scanned: {', '.join(sorted(unscanned)[:5])}"
                    ),
                    blocking=False,
                )
            )
    review = results.get("review", {})
    if review.get("approved") is not True:
        for comment in review.get("comments", [])[:10]:
            if str(comment.get("severity", "")).upper() in {"BLOCKER", "MAJOR"}:
                text = str(
                    comment.get("comment") or comment.get("message", "")
                ).strip()
                if text:
                    risks.append(
                        UnresolvedRisk(description=f"Review: {text}", blocking=False)
                    )
    if review.get("error"):
        risks.append(
            UnresolvedRisk(
                description=f"Code review did not complete: {review['error']}",
                blocking=False,
            )
        )
    return risks


def _passed_evidence_of_kind(
    state: OrchestratorState, kind: EvidenceKind
) -> VerificationEvidence:
    """Return the newest passing evidence of *kind* recorded by this run."""
    for raw in reversed(state.get("verification_evidence", [])):
        evidence = VerificationEvidence.model_validate(raw)
        if evidence.kind == kind:
            if evidence.result == EvidenceResult.FAILED:
                raise ValueError(f"Latest {kind.value} evidence failed")
            return evidence
    raise ValueError(f"No {kind.value} evidence was recorded")


_CRITERION_DEFINITIONS: tuple[tuple[str, str, VerificationMethod, bool], ...] = (
    (
        "spec",
        "A task-specific acceptance test was observed failing before the change",
        VerificationMethod.TEST,
        True,
    ),
    (
        "artifact",
        "A non-empty bounded artifact manifest is observed",
        VerificationMethod.ARTIFACT,
        True,
    ),
    (
        "static_check",
        "The changed Python artifacts pass deterministic syntax and lint checks",
        VerificationMethod.COMMAND,
        True,
    ),
    # Advisory: recorded and reported, but deterministic evidence decides
    # completion.  A model opinion with veto power produces false failures.
    (
        "review",
        "The complete delivered change set was reviewed and findings recorded",
        VerificationMethod.REVIEW,
        False,
    ),
    (
        "security",
        "The changed Python artifacts pass a deterministic security scan",
        VerificationMethod.COMMAND,
        True,
    ),
    (
        "test",
        "The delivered artifact digest passes the configured Docker test command",
        VerificationMethod.TEST,
        True,
    ),
)


def _criterion_id(task_id: UUID, name: str) -> UUID:
    return uuid5(NAMESPACE_URL, f"{task_id}:criterion:{name}")


def _lifecycle_criteria(
    task: Task, *, spec_enabled: bool = True, security_enabled: bool = True
) -> list[AcceptanceCriterion]:
    """Build the criteria this run will be held to.

    The specification and security gates are optional configuration, so they are
    absent from the contract when disabled rather than present and vacuously
    satisfied.
    """
    disabled = {
        name
        for name, enabled in (("spec", spec_enabled), ("security", security_enabled))
        if not enabled
    }
    return [
        AcceptanceCriterion(
            criterion_id=_criterion_id(task.task_id, name),
            description=description,
            verification_method=method,
            required=required,
        )
        for name, description, method, required in _CRITERION_DEFINITIONS
        if name not in disabled
    ]


def _action_record(
    task: Task,
    raw_plan: list[dict[str, Any]],
    worker: WorkerType,
    *,
    request: dict[str, Any],
    success: bool,
    exit_code: int | None = None,
    stdout: str = "",
    stderr: str = "",
    timed_out: bool = False,
    duration_ms: int = 0,
    data: dict[str, Any] | None = None,
) -> ActionRecord:
    step = next(
        (PlanStep.model_validate(item) for item in raw_plan if item.get("worker") == worker.value),
        None,
    )
    if step is None:
        raise ValueError(f"No plan step exists for {worker.value}")
    return ActionRecord(
        task_id=task.task_id,
        step_id=step.step_id,
        kind=(
            ActionKind.TOOL_CALL
            if worker in {WorkerType.VERIFIER, WorkerType.STATIC_CHECKER}
            else ActionKind.MODEL_CALL
        ),
        request=request,
        completed_at=datetime.now(timezone.utc),
        observation=Observation(
            success=success,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            duration_ms=max(0, int(duration_ms)),
            timed_out=timed_out,
            data=data or {},
        ),
    )


def _latest_action(
    actions: list[ActionRecord], request_key: str, request_value: Any
) -> ActionRecord:
    for action in reversed(actions):
        if action.request.get(request_key) == request_value and action.observation:
            if action.observation.success:
                return action
    raise ValueError(f"No successful recorded action for {request_key}={request_value}")


def _artifact_action(actions: list[ActionRecord], path: str) -> ActionRecord:
    """Return the newest successful action that actually touched *path*.

    The acceptance test is authored by the spec step, so provenance is defined by
    "which recorded action wrote this file", not by which agent it was.
    """
    for action in reversed(actions):
        if (
            action.observation
            and action.observation.success
            and path in action.observation.data.get("touched_paths", [])
        ):
            return action
    raise ValueError(f"No successful recorded action produced artifact {path}")


def _coding_attempt(state: OrchestratorState) -> int:
    return state.get("retry_counts", {}).get("coding", 0) + 1


def _set_plan_status(
    raw_plan: list[dict[str, Any]], updates: dict[WorkerType, PlanStepStatus]
) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    for raw in raw_plan:
        step = PlanStep.model_validate(raw)
        status = updates.get(step.worker, step.status)
        plan.append(step.model_copy(update={"status": status}).model_dump(mode="json"))
    return plan


def _reset_plan_for_repair(
    raw_plan: list[dict[str, Any]], implementer_attempt: int
) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    for raw in raw_plan:
        step = PlanStep.model_validate(raw)
        update: dict[str, Any] = {"status": PlanStepStatus.PENDING}
        if step.worker == WorkerType.IMPLEMENTER:
            update["attempt"] = implementer_attempt
        plan.append(step.model_copy(update=update).model_dump(mode="json"))
    return plan


def _assemble_output(
    state: OrchestratorState,
    *,
    decision: TerminalDecision,
    evidence: list[VerificationEvidence],
    artifacts: list[ArtifactChange],
    changed_files: list[dict[str, Any]],
) -> dict[str, Any]:
    results = state.get("agent_results", {})
    outcomes = {item.criterion_id: item for item in decision.criteria}
    acceptance_criteria = []
    for raw in state.get("acceptance_criteria", []):
        criterion = AcceptanceCriterion.model_validate(raw)
        outcome = outcomes[criterion.criterion_id]
        acceptance_criteria.append(
            criterion.model_copy(
                update={
                    "status": outcome.status,
                    "required": outcome.required,
                    "evidence_ids": outcome.evidence_ids,
                }
            ).model_dump(mode="json")
        )
    return {
        "status": TaskStatus.COMPLETED.value,
        "plan": state.get("plan", []),
        "changed_files": changed_files,
        "artifact_digest": state.get("artifact_digest"),
        "spec": state.get("spec", {}),
        "risk_tier": state.get("risk_tier"),
        "risk_reasons": state.get("risk_reasons", []),
        "coding": results.get("coding"),
        "static_checks": results.get("static_checks"),
        "review": results.get("review"),
        "security": results.get("security"),
        "testing": results.get("testing"),
        "retry_counts": state.get("retry_counts", {}),
        "progress_history": state.get("progress_history", []),
        "evidence": [item.model_dump(mode="json") for item in evidence],
        "artifacts": [item.model_dump(mode="json") for item in artifacts],
        "actions": state.get("action_records", []),
        "acceptance_criteria": acceptance_criteria,
        "terminal_decision": decision.model_dump(mode="json"),
    }


def _failure_update(state: OrchestratorState, error: str) -> dict[str, Any]:
    run = TaskRun.model_validate(state["run_data"])
    if run.status not in {RunStatus.FAILED, RunStatus.BLOCKED}:
        run = run.transition_to(RunStatus.FAILED)
    return {
        "run_data": run.model_dump(mode="json"),
        "status": TaskStatus.FAILED.value,
        "error": error,
    }


def _enter_status(run: TaskRun, target: RunStatus) -> TaskRun:
    """Enter *target* idempotently.

    The transition table exists to reject illegal moves.  Re-entering the status a
    run is already in is not a move, and it happens legitimately when an optional
    stage such as review is skipped.
    """
    return run if run.status == target else run.transition_to(target)


def _halt_update(state: OrchestratorState, reason: str) -> dict[str, Any]:
    """Stop the run without claiming an internal failure.

    An exhausted budget is a gate that did not pass, so the run is blocked rather
    than failed: the distinction matters for the false-completion and failure
    category metrics.
    """
    run = TaskRun.model_validate(state["run_data"])
    if run.status not in {RunStatus.FAILED, RunStatus.BLOCKED}:
        run = run.transition_to(RunStatus.BLOCKED)
    return {
        "run_data": run.model_dump(mode="json"),
        "status": TaskStatus.BLOCKED.value,
        "error": reason,
    }


def _state_halted(state: OrchestratorState) -> bool:
    """True when a node already decided the run cannot continue."""
    return state.get("status") in {
        TaskStatus.FAILED.value,
        TaskStatus.BLOCKED.value,
    }


def _failed_result(error: str) -> dict[str, Any]:
    return {
        "status": TaskStatus.FAILED.value,
        "agent_results": {},
        "final_output": None,
        "error": error,
        "retry_counts": {},
    }


def _merge_update(accumulated: dict[str, Any], update: dict[str, Any]) -> None:
    for key, value in update.items():
        if key == "agent_results" and isinstance(value, dict):
            accumulated["agent_results"] = {
                **accumulated.get("agent_results", {}),
                **value,
            }
        else:
            accumulated[key] = value


async def _emit_progress(
    callback: Any, task_id: str, node: str, state: dict[str, Any]
) -> None:
    if not callback:
        return
    event = {
        "event": "node_completed",
        "node": node,
        "task_id": task_id,
        "status": state.get("status"),
        "retry_counts": state.get("retry_counts", {}),
    }
    try:
        await callback(event)
    except Exception:
        logger.warning("progress_callback_failed", task_id=task_id, node=node)


async def _cancellation_requested(callback: Any) -> bool:
    if callback is None:
        return False
    value = callback()
    if inspect.isawaitable(value):
        value = await value
    return bool(value)
