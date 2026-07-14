"""Fair paired repository-task runner for multi-agent vs one governed agent."""

from __future__ import annotations

import asyncio
import time
import inspect
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from benchmarks.repository_suite import hidden_test_path, prepare_repository_task
from src.agents.coding import CodingAgent
from src.core.models import Task, TaskStatus
from src.execution import DockerCommandExecutor
from src.evaluation.models import (
    EvaluationVariant, FailureCategory, ToolMetrics, TrialResult,
)
from src.tools.governance import GovernedToolScope, ToolActor, ToolProfile
from src.tools.registry import ToolRegistry


class PairedAgentEvaluator:
    """Runs paired trials sequentially to keep telemetry and rate limits honest."""

    def __init__(
        self, *, settings: Any, llm: Any, orchestrator: Any,
        coding_agent: CodingAgent, cooldown_seconds: float = 0.5,
        progress_callback: Any = None, tool_provider: Any = None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.orchestrator = orchestrator
        self.coding_agent = coding_agent
        self.cooldown_seconds = max(0.0, cooldown_seconds)
        self.progress_callback = progress_callback
        self.tool_provider = tool_provider

    async def run(self, problems: list[dict[str, Any]]) -> list[TrialResult]:
        results: list[TrialResult] = []
        for index, problem in enumerate(problems):
            # Alternate order to reduce systematic warm-cache/provider bias.
            variants = (
                [EvaluationVariant.MULTI_AGENT, EvaluationVariant.SINGLE_AGENT]
                if index % 2 == 0
                else [EvaluationVariant.SINGLE_AGENT, EvaluationVariant.MULTI_AGENT]
            )
            for variant in variants:
                await self._progress({
                    "event": "trial_started", "task_id": problem["task_id"],
                    "variant": variant.value,
                })
                result = await (
                    self._run_multi(problem)
                    if variant == EvaluationVariant.MULTI_AGENT
                    else self._run_single(problem)
                )
                results.append(result)
                await self._progress({
                    "event": "trial_completed", "task_id": problem["task_id"],
                    "variant": variant.value,
                    "verified_success": result.verified_success,
                })
                delay = self.cooldown_seconds * (2 if result.rate_limit_retries else 1)
                if delay:
                    await asyncio.sleep(delay)
        return results

    async def _progress(self, event: dict[str, Any]) -> None:
        if not self.progress_callback:
            return
        value = self.progress_callback(event)
        if inspect.isawaitable(value):
            await value

    async def _run_multi(self, problem: dict[str, Any]) -> TrialResult:
        task = Task(
            title=f"Evaluation: {problem.get('entry_point') or problem['title']}",
            description=_evaluation_description(problem),
        )
        task, _ = self._prepare_task(task, problem)
        started = time.perf_counter()
        try:
            result = await self.orchestrator.run(task)
            inference = (
                (result.get("final_output") or {}).get("inference")
                or result.get("inference", {})
            )
            observations = result.get("tool_observations", [])
            lifecycle_status, lifecycle_error = _lifecycle_result(result)
            claimed = lifecycle_status == TaskStatus.COMPLETED.value
            repair_attempts = int(result.get("retry_counts", {}).get("coding", 0))
            verification, category = await self._verify(task, problem)
            if lifecycle_status != TaskStatus.COMPLETED.value:
                category = (
                    FailureCategory.LIFECYCLE_BLOCKED
                    if lifecycle_status == TaskStatus.BLOCKED.value
                    else FailureCategory.LIFECYCLE_FAILED
                )
            if int(inference.get("rate_limit_exhaustions", 0)):
                category = FailureCategory.MODEL_RATE_LIMIT
                verification = {**verification, "passed": False, "error_type": "model_rate_limit"}
            return _trial(
                problem, EvaluationVariant.MULTI_AGENT, started,
                verification, category, claimed, inference, observations,
                repair_attempts=repair_attempts,
                lifecycle_status=lifecycle_status,
                lifecycle_error=lifecycle_error,
            )
        except Exception as exc:
            usage = await self.llm.token_ledger.finish_task(str(task.task_id))
            metrics = self.llm.finish_task_metrics(str(task.task_id))
            return _exception_trial(
                problem, EvaluationVariant.MULTI_AGENT, started, exc,
                {**usage.model_dump(), **metrics},
            )

    async def _run_single(self, problem: dict[str, Any]) -> TrialResult:
        task = Task(
            title=f"Single-agent evaluation: {problem.get('entry_point') or problem['title']}",
            description=_evaluation_description(problem),
        )
        task, task_dir = self._prepare_task(task, problem)
        base_tools = (
            await self.tool_provider.create_filesystem_scope(task_dir)
            if self.tool_provider is not None
            and hasattr(self.tool_provider, "create_filesystem_scope")
            else ToolRegistry(str(task_dir))
        )
        profile = ToolProfile.for_actor(
            ToolActor.IMPLEMENTER,
            max_calls=self.settings.tool_max_calls_per_agent,
            max_writes=self.settings.tool_max_writes_per_agent,
            max_commands=self.settings.tool_max_commands_per_agent,
            max_output_bytes=self.settings.tool_max_output_bytes_per_agent,
            max_single_output_bytes=self.settings.tool_max_single_output_bytes,
        )
        tools = GovernedToolScope(base_tools, task.task_id, profile, workspace_root=task_dir)
        started = time.perf_counter()
        claimed = False
        try:
            agent_result = await self.coding_agent.run(task, tools=tools)
            claimed = not bool(agent_result.get("error"))
            lifecycle_status = (
                TaskStatus.COMPLETED.value if claimed else TaskStatus.FAILED.value
            )
            verification, category = await self._verify(task, problem)
            if agent_result.get("error"):
                category = FailureCategory.MODEL_ERROR
                verification = {**verification, "passed": False, "error_type": "model_error"}
            usage = await self.llm.token_ledger.finish_task(str(task.task_id))
            metrics = self.llm.finish_task_metrics(str(task.task_id))
            inference = {**usage.model_dump(), **metrics}
            if int(inference.get("rate_limit_exhaustions", 0)):
                category = FailureCategory.MODEL_RATE_LIMIT
                verification = {**verification, "passed": False, "error_type": "model_rate_limit"}
            return _trial(
                problem, EvaluationVariant.SINGLE_AGENT, started,
                verification, category, claimed, inference,
                [item.model_dump(mode="json") for item in tools.observations],
                lifecycle_status=lifecycle_status,
                lifecycle_error=agent_result.get("error"),
            )
        except Exception as exc:
            usage = await self.llm.token_ledger.finish_task(str(task.task_id))
            metrics = self.llm.finish_task_metrics(str(task.task_id))
            return _exception_trial(
                problem, EvaluationVariant.SINGLE_AGENT, started, exc,
                {**usage.model_dump(), **metrics},
                [item.model_dump(mode="json") for item in tools.observations], claimed,
            )
        finally:
            close = getattr(base_tools, "close", None)
            if callable(close):
                value = close()
                if inspect.isawaitable(value):
                    await value

    async def _verify(
        self, task: Task, problem: dict[str, Any]
    ) -> tuple[dict[str, Any], FailureCategory]:
        return await self._verify_repository(task, problem)

    def _prepare_task(self, task: Task, problem: dict[str, Any]) -> tuple[Task, Path]:
        task = task.model_copy(update={
            "metadata": {
                **task.metadata,
                "_agentforge": {
                    **task.metadata.get("_agentforge", {}),
                    "repository_summary": {
                        "tests": {"commands": [problem["test_command"]]},
                    },
                },
            },
        })
        return prepare_repository_task(task, self.settings.workspace_dir)

    async def _verify_repository(
        self, task: Task, problem: dict[str, Any]
    ) -> tuple[dict[str, Any], FailureCategory]:
        task_dir = self.settings.workspace_dir.expanduser().resolve() / str(task.task_id)
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=task_dir, check=False, capture_output=True, text=True,
        )
        changed_files = sorted(
            line[3:] for line in status.stdout.splitlines()
            if len(line) > 3 and not _generated_repository_path(line[3:])
        )
        if status.returncode != 0:
            return {
                "passed": False, "timeout": False, "error_type": "git_status_failed",
                "changed_files": [],
            }, FailureCategory.TOOL_ERROR
        if not changed_files:
            return {
                "passed": False, "timeout": False, "error_type": "no_artifact_change",
                "changed_files": [],
            }, FailureCategory.VERIFICATION_FAILED

        verification_root = self.settings.workspace_dir.expanduser().resolve()
        with tempfile.TemporaryDirectory(prefix="repo-eval-", dir=verification_root) as temp:
            candidate = Path(temp) / "repository"
            shutil.copytree(task_dir, candidate, ignore=shutil.ignore_patterns(".git"))
            hidden_target = candidate / "tests" / "test_hidden_acceptance.py"
            shutil.copy2(hidden_test_path(problem), hidden_target)
            executor = DockerCommandExecutor(candidate)
            outcome = await asyncio.to_thread(
                executor.execute,
                str(problem.get("test_command") or "python -m pytest -q"),
                int(problem.get("timeout_seconds") or 60),
            )
        category = (
            FailureCategory.NONE if outcome.success
            else FailureCategory.TIMEOUT if outcome.timed_out
            else FailureCategory.VERIFICATION_FAILED
        )
        return {
            "passed": outcome.success,
            "timeout": outcome.timed_out,
            "error_type": None if outcome.success else category.value,
            "changed_files": changed_files,
            "backend": outcome.backend,
            "image": outcome.image,
            "exit_code": outcome.exit_code,
        }, category


def _trial(
    problem: dict[str, Any], variant: EvaluationVariant, started: float,
    verification: dict[str, Any], category: FailureCategory, claimed: bool,
    inference: dict[str, Any], observations: list[dict[str, Any]],
    repair_attempts: int = 0,
    lifecycle_status: str = TaskStatus.FAILED.value,
    lifecycle_error: str | None = None,
) -> TrialResult:
    return TrialResult(
        task_id=problem["task_id"], variant=variant,
        verified_success=bool(verification.get("passed")),
        subject_claimed_completion=claimed, failure_category=category,
        lifecycle_status=lifecycle_status, lifecycle_error=lifecycle_error,
        latency_ms=max(0, int((time.perf_counter() - started) * 1000)),
        input_tokens=int(inference.get("input_tokens", 0)),
        output_tokens=int(inference.get("output_tokens", 0)),
        consumed_tokens=int(inference.get("consumed_tokens", 0)),
        model_calls=int(inference.get("provider_calls", 0)),
        cost_usd=int(inference.get("cost_micro_usd", 0)) / 1_000_000,
        repair_attempts=repair_attempts,
        tool_metrics=_tool_metrics(observations),
        transient_model_retries=int(inference.get("transient_retries", 0)),
        provider_fallbacks=int(inference.get("fallbacks", 0)),
        rate_limit_retries=int(inference.get("rate_limit_retries", 0)),
        rate_limit_exhausted=bool(inference.get("rate_limit_exhaustions", 0)),
        verification=verification,
    )


def _exception_trial(
    problem: dict[str, Any], variant: EvaluationVariant, started: float,
    exc: Exception, metrics: dict[str, Any], observations: list[dict[str, Any]] | None = None,
    claimed: bool = False,
) -> TrialResult:
    rate_limited = _is_rate_limit(exc) or bool(metrics.get("rate_limit_exhaustions", 0))
    return TrialResult(
        task_id=problem["task_id"], variant=variant, verified_success=False,
        subject_claimed_completion=claimed,
        lifecycle_status=TaskStatus.FAILED.value,
        lifecycle_error=str(exc),
        failure_category=FailureCategory.MODEL_RATE_LIMIT if rate_limited else FailureCategory.INTERNAL_ERROR,
        error_type=type(exc).__name__,
        latency_ms=max(0, int((time.perf_counter() - started) * 1000)),
        model_calls=int(metrics.get("provider_calls", 0)),
        input_tokens=int(metrics.get("input_tokens", 0)),
        output_tokens=int(metrics.get("output_tokens", 0)),
        consumed_tokens=int(metrics.get("consumed_tokens", 0)),
        transient_model_retries=int(metrics.get("transient_retries", 0)),
        provider_fallbacks=int(metrics.get("fallbacks", 0)),
        rate_limit_retries=int(metrics.get("rate_limit_retries", 0)),
        rate_limit_exhausted=rate_limited,
        tool_metrics=_tool_metrics(observations or []),
        verification={"passed": False, "timeout": False, "error_type": type(exc).__name__},
    )


def _tool_metrics(observations: list[dict[str, Any]]) -> ToolMetrics:
    return ToolMetrics(
        calls=len(observations),
        successes=sum(bool(item.get("success")) for item in observations),
        denials=sum(item.get("error_code") in {
            "unauthorized", "invalid_arguments", "policy_denied", "approval_required",
        } for item in observations),
        retried_calls=sum(int(item.get("attempts", 0)) > 1 for item in observations),
    )


def _is_rate_limit(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None)
    return status == 429 or "ratelimit" in type(exc).__name__.lower()


def _generated_repository_path(path: str) -> bool:
    parts = Path(path).parts
    return bool(
        {"__pycache__", ".pytest_cache", ".venv"} & set(parts)
        or path.endswith((".pyc", ".pyo"))
    )


def _lifecycle_result(result: dict[str, Any]) -> tuple[str, str | None]:
    """Read the orchestrator's terminal state and fail closed on contradictions."""
    allowed = {
        TaskStatus.COMPLETED.value,
        TaskStatus.BLOCKED.value,
        TaskStatus.FAILED.value,
    }
    status = str(result.get("status") or "")
    error = result.get("error")
    final_output = result.get("final_output")
    decision_status = None
    if isinstance(final_output, dict):
        decision = final_output.get("terminal_decision")
        if isinstance(decision, dict):
            decision_status = decision.get("status")
    if status not in allowed:
        return TaskStatus.FAILED.value, f"Non-terminal lifecycle status: {status or 'missing'}"
    if decision_status is not None and decision_status != status:
        return (
            TaskStatus.FAILED.value,
            f"Terminal decision {decision_status!r} disagrees with lifecycle {status!r}",
        )
    return status, str(error) if error else None


def _evaluation_description(problem: dict[str, Any]) -> str:
    return (
        f"{problem['instruction']}\n\n"
        "Work inside the selected Python repository. Inspect relevant production code and "
        "existing tests, make the smallest maintainable change, and run python -m pytest -q. "
        "Use repository tools for all reads, writes, searches, and commands. Independent "
        "acceptance tests will run later in a disposable Docker container."
    )
