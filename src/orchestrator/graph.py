"""Fail-closed LangGraph lifecycle for repository coding tasks.

The topology is intentionally explicit: plan -> code -> review/security ->
container verification -> complete, with one bounded repair edge back to code.
Model claims never substitute for observed files or command evidence.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import subprocess
import inspect
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import structlog
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.agents.coding import CodingAgent
from src.agents.review import ReviewAgent
from src.agents.security import SecurityAgent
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
from src.tools.governance import GovernedToolScope, ToolActor, ToolProfile
from src.approvals.service import ApprovalService

logger = structlog.get_logger(__name__)

_ROUTE_REPAIR = "repair"
_ROUTE_BLOCKED = "blocked"
_ROUTE_TEST = "test"
_ROUTE_FINALIZE = "finalize"
_AGENT_TIMEOUT_SECONDS = 250
_MAX_CHANGED_FILES = 20
_MAX_REVIEW_CHARS = 30_000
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
        self.coding_agent = CodingAgent(llm_provider, tools, rag_retriever)
        self.review_agent = ReviewAgent(llm_provider, tools, rag_retriever)
        self.security_agent = SecurityAgent(llm_provider, tools, rag_retriever)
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
        task_dir.mkdir(parents=True, exist_ok=True)
        identity_error = _workspace_identity_error(task_dir, base_revision)
        if identity_error:
            return _failed_result(identity_error)

        run = TaskRun(
            task_id=task.task_id,
            repository_id=repository_id,
            base_revision=base_revision,
            request=task.description,
            budgets=RunBudgets(repair_attempts=self.settings.max_agent_retries),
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
            "artifact_digest": None,
            "retry_counts": {},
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
                ToolProfile.for_actor(actor, **profile_kwargs),
                workspace_root=task_dir,
                approval_service=self.approvals,
            )
            for actor in (
                ToolActor.IMPLEMENTER,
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
                await self.memory.commit_verified_run(memory_scope, task, result)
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

        async def planning(state: OrchestratorState) -> dict[str, Any]:
            task = task_from(state)
            error = _workspace_identity_error(
                task_dir_for(task), run_from(state).base_revision
            )
            if error:
                return _failure_update(state, error)
            plan = await orch.planner.plan(task)
            if not plan:
                return _failure_update(state, "Planner produced no executable steps")
            run = run_from(state).model_copy(update={"current_plan_revision": 1})
            run = run.transition_to(RunStatus.EXECUTING)
            return {
                "plan": plan,
                "acceptance_criteria": [
                    item.model_dump(mode="json") for item in _lifecycle_criteria(task)
                ],
                "run_data": run.model_dump(mode="json"),
                "status": TaskStatus.EXECUTING.value,
            }

        async def coding(state: OrchestratorState) -> dict[str, Any]:
            task = task_from(state)
            task_dir = task_dir_for(task)
            error = _workspace_identity_error(task_dir, run_from(state).base_revision)
            if error:
                return _failure_update(state, error)
            plan_context = json.dumps(state.get("plan", []), indent=2)[:10_000]
            coding_task = task.model_copy(
                update={
                    "description": (
                        f"{task.description}\n\n## Typed Execution Plan\n{plan_context}"
                    )
                }
            )
            proxy = orch._governed_tools[str(task.task_id)][ToolActor.IMPLEMENTER]
            tool_observation_start = len(proxy.observations)
            before_attempt = _workspace_snapshot(task_dir)
            result = await _safe_run(orch.coding_agent, coding_task, "coding", proxy)
            coding_tool_observations = [
                item.model_dump(mode="json")
                for item in proxy.observations[tool_observation_start:]
            ]
            current = _workspace_snapshot(task_dir)
            attempt_changes = _changed_files(before_attempt, current)
            changes = _changed_files(state["baseline_snapshot"], current)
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
                return {
                    **_failure_update(state, f"Coding failed: {reason}"),
                    "agent_results": {"coding": result},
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
                "changed_files": changes,
                "artifact_digest": _artifact_digest(changes),
                "action_records": action_records,
                "plan": _set_plan_status(
                    state.get("plan", []),
                    {WorkerType.IMPLEMENTER: PlanStepStatus.SUCCEEDED},
                ),
                "status": TaskStatus.EXECUTING.value,
            }

        async def review(state: OrchestratorState) -> dict[str, Any]:
            task = task_from(state)
            error = _workspace_identity_error(
                task_dir_for(task), run_from(state).base_revision
            )
            if error:
                return _failure_update(state, error)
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
            review_result, security_result = await asyncio.gather(
                _safe_run(orch.review_agent, review_task, "review"),
                _safe_run(orch.security_agent, review_task, "security"),
            )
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
                success=review_result.get("approved") is True,
                data={
                    "result": review_result,
                    "context_tool_observations": context_tool_observations,
                },
            )
            security_action = _action_record(
                task,
                state.get("plan", []),
                WorkerType.SECURITY,
                request={"agent": "security", "artifact_digest": state["artifact_digest"]},
                success=security_result.get("passed") is True,
                data={"result": security_result},
            )
            run = run_from(state).transition_to(RunStatus.REVIEWING)
            plan = _set_plan_status(
                state.get("plan", []),
                {
                    WorkerType.REVIEWER: (
                        PlanStepStatus.SUCCEEDED
                        if review_result.get("approved") is True
                        else PlanStepStatus.FAILED
                    ),
                    WorkerType.SECURITY: (
                        PlanStepStatus.SUCCEEDED
                        if security_result.get("passed") is True
                        else PlanStepStatus.FAILED
                    ),
                },
            )
            return {
                "run_data": run.model_dump(mode="json"),
                "plan": plan,
                "action_records": [
                    *state.get("action_records", []),
                    review_action.model_dump(mode="json"),
                    security_action.model_dump(mode="json"),
                ],
                "status": TaskStatus.REVIEWING.value,
                "agent_results": {
                    "review": review_result,
                    "security": security_result,
                },
            }

        async def test(state: OrchestratorState) -> dict[str, Any]:
            task = task_from(state)
            task_dir = task_dir_for(task)
            run = run_from(state)
            error = _workspace_identity_error(task_dir, run.base_revision)
            if error:
                return _failure_update(state, error)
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
            run = run.transition_to(RunStatus.VERIFYING)
            return {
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
                "verification_evidence": [evidence.model_dump(mode="json")],
                "action_records": [
                    *state.get("action_records", []),
                    test_action.model_dump(mode="json"),
                ],
                "changed_files": after_changes,
                "artifact_digest": after_digest,
            }

        async def repair(state: OrchestratorState) -> dict[str, Any]:
            original = task_from(state, original=True)
            retry_counts = dict(state.get("retry_counts", {}))
            retry_counts["coding"] = retry_counts.get("coding", 0) + 1
            feedback = _collect_feedback(state)
            repair_task = original.model_copy(
                update={
                    "description": (
                        f"{original.description}\n\n"
                        "## Verified feedback from the previous attempt\n"
                        f"{feedback}\n\nRepair all blocking failures and rerun relevant tests."
                    ),
                    "metadata": {
                        **original.metadata,
                        "is_retry": True,
                        "retry_count": retry_counts["coding"],
                    },
                }
            )
            run = run_from(state).transition_to(RunStatus.EXECUTING)
            return {
                "task_data": repair_task.model_dump(mode="json"),
                "run_data": run.model_dump(mode="json"),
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
                "error": state.get("error") or "A required lifecycle gate did not pass",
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
            if not _review_passed(results) or testing.get("success") is not True:
                return _failure_update(state, "Completion evidence is incomplete")
            evidence, artifacts, criteria = _completion_records(
                task, state, current_changes
            )
            decision = TerminalDecision(
                task_id=task.task_id,
                status=RunStatus.COMPLETED,
                reason="Observed changes passed review, security, and container tests",
                criteria=criteria,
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
            return _ROUTE_BLOCKED if _state_failed(state) else "review"

        def after_planning(state: OrchestratorState) -> str:
            return _ROUTE_BLOCKED if _state_failed(state) else "coding"

        def after_review(state: OrchestratorState) -> str:
            if _state_failed(state):
                return _ROUTE_BLOCKED
            if _review_passed(state.get("agent_results", {})):
                return _ROUTE_TEST
            return _repair_or_block(state, orch.settings.max_agent_retries)

        def after_test(state: OrchestratorState) -> str:
            if _state_failed(state):
                return _ROUTE_BLOCKED
            if state.get("agent_results", {}).get("testing", {}).get("success") is True:
                return _ROUTE_FINALIZE
            return _repair_or_block(state, orch.settings.max_agent_retries)

        builder: StateGraph = StateGraph(OrchestratorState)
        builder.add_node("planning", planning)
        builder.add_node("coding", coding)
        builder.add_node("review", review)
        builder.add_node("test", test)
        builder.add_node("repair", repair)
        builder.add_node("finalize", finalize)
        builder.add_node("blocked", blocked)
        builder.add_edge(START, "planning")
        builder.add_conditional_edges(
            "planning",
            after_planning,
            {"coding": "coding", _ROUTE_BLOCKED: "blocked"},
        )
        builder.add_conditional_edges(
            "coding", after_coding, {"review": "review", _ROUTE_BLOCKED: "blocked"}
        )
        builder.add_conditional_edges(
            "review",
            after_review,
            {_ROUTE_TEST: "test", _ROUTE_REPAIR: "repair", _ROUTE_BLOCKED: "blocked"},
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


async def _safe_run(agent: Any, task: Task, label: str, tools: Any = None) -> dict[str, Any]:
    try:
        call = agent.run(task, tools=tools) if tools is not None else agent.run(task)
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
    summary = task.metadata.get("_agentforge", {}).get("repository_summary", {})
    commands = summary.get("tests", {}).get("commands", [])
    if commands and isinstance(commands[0], str) and commands[0].strip():
        return commands[0].strip()
    return "pytest -q --tb=short"


async def _run_tests(tools: Any, command: str) -> dict[str, Any]:
    result = await tools.execute("run_command", {"command": command, "timeout": 120})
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


def _review_passed(results: dict[str, Any]) -> bool:
    review = results.get("review", {})
    security = results.get("security", {})
    return (
        review.get("approved") is True
        and not review.get("error")
        and security.get("passed") is True
        and not security.get("error")
    )


def _repair_or_block(state: OrchestratorState, maximum: int) -> str:
    retries = state.get("retry_counts", {}).get("coding", 0)
    if retries >= maximum:
        return _ROUTE_BLOCKED
    return _ROUTE_REPAIR


def _collect_feedback(state: OrchestratorState) -> str:
    results = state.get("agent_results", {})
    lines: list[str] = []
    review = results.get("review", {})
    for comment in review.get("comments", [])[:10]:
        if comment.get("severity", "").upper() in {"BLOCKER", "MAJOR"}:
            lines.append(f"Review: {comment.get('comment') or comment.get('message', '')}")
    security = results.get("security", {})
    for finding in security.get("findings", [])[:10]:
        if finding.get("severity", "").upper() in {"BLOCKER", "MAJOR"}:
            lines.append(f"Security: {finding.get('description', '')}")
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
    review_action = _latest_action(actions, "agent", "review")
    security_action = _latest_action(actions, "agent", "security")
    # Fail closed if the deterministic test command has no recorded action.
    _latest_action(actions, "command", state["agent_results"]["testing"]["command"])
    evidence = [
        VerificationEvidence(
            task_id=task.task_id,
            kind=EvidenceKind.ARTIFACT,
            subject=state["artifact_digest"] or "artifact-manifest",
            result=EvidenceResult.PASSED,
            action_id=_artifact_action(actions, changes[0]["path"]).action_id,
            summary=f"Observed {len(changes)} changed files",
        ),
        VerificationEvidence(
            task_id=task.task_id,
            kind=EvidenceKind.REVIEW,
            subject="code-review",
            result=EvidenceResult.PASSED,
            action_id=review_action.action_id,
            summary="Code review approved",
        ),
        VerificationEvidence(
            task_id=task.task_id,
            kind=EvidenceKind.SECURITY,
            subject="security-review",
            result=EvidenceResult.PASSED,
            action_id=security_action.action_id,
            summary="Security review passed",
        ),
        VerificationEvidence.model_validate(state["verification_evidence"][-1]),
    ]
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
    acceptance = [
        AcceptanceCriterion.model_validate(item)
        for item in state["acceptance_criteria"]
    ]
    if len(acceptance) != len(evidence):
        raise ValueError("Lifecycle criteria do not match completion evidence")
    criteria = [
        CriterionOutcome(
            criterion_id=criterion.criterion_id,
            required=criterion.required,
            status=CriterionStatus.VERIFIED,
            evidence_ids=[item.evidence_id],
        )
        for criterion, item in zip(acceptance, evidence, strict=True)
    ]
    return evidence, artifacts, criteria


def _lifecycle_criteria(task: Task) -> list[AcceptanceCriterion]:
    definitions = (
        ("artifact", "A non-empty bounded artifact manifest is observed", VerificationMethod.ARTIFACT),
        ("review", "The complete delivered change set is approved by code review", VerificationMethod.REVIEW),
        ("security", "The complete delivered change set passes security review", VerificationMethod.REVIEW),
        ("test", "The delivered artifact digest passes the configured Docker test command", VerificationMethod.TEST),
    )
    return [
        AcceptanceCriterion(
            criterion_id=uuid5(NAMESPACE_URL, f"{task.task_id}:criterion:{name}"),
            description=description,
            verification_method=method,
        )
        for name, description, method in definitions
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
        kind=ActionKind.TOOL_CALL if worker == WorkerType.VERIFIER else ActionKind.MODEL_CALL,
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
    for action in reversed(actions):
        if (
            action.request.get("agent") == "coding"
            and action.observation
            and action.observation.success
            and path in action.observation.data.get("touched_paths", [])
        ):
            return action
    raise ValueError(f"No successful coding action recorded for artifact {path}")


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
                    "evidence_ids": outcome.evidence_ids,
                }
            ).model_dump(mode="json")
        )
    return {
        "status": TaskStatus.COMPLETED.value,
        "plan": state.get("plan", []),
        "changed_files": changed_files,
        "artifact_digest": state.get("artifact_digest"),
        "coding": results.get("coding"),
        "review": results.get("review"),
        "security": results.get("security"),
        "testing": results.get("testing"),
        "retry_counts": state.get("retry_counts", {}),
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


def _state_failed(state: OrchestratorState) -> bool:
    return state.get("status") == TaskStatus.FAILED.value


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
