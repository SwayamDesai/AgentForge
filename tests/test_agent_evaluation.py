from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from benchmarks.agent_eval_runner import PairedAgentEvaluator
from src.core.model_routing import TokenUsageSnapshot
from src.core.models import LLMResponse, RAGContext, Task, ToolCall, ToolResult
from src.agents.coding import CodingAgent
from src.evaluation.models import (
    EvaluationVariant, FailureCategory, ToolMetrics, TrialResult,
)
from src.evaluation.scoring import build_report


PROBLEM = {
    "task_id": "repository/add",
    "title": "Implement add",
    "instruction": "Implement add(a, b) in solution.py.",
    "benchmark_type": "repository",
    "test_command": "python -m pytest -q",
}


class Ledger:
    async def finish_task(self, _task_id: str) -> TokenUsageSnapshot:
        return TokenUsageSnapshot(consumed_tokens=12, calls=1)


class FakeLLM:
    def __init__(self) -> None:
        self.token_ledger = Ledger()

    def finish_task_metrics(self, _task_id: str) -> dict[str, int]:
        return {"provider_calls": 1, "input_tokens": 8, "output_tokens": 4}


class ExhaustedLLM(FakeLLM):
    def finish_task_metrics(self, _task_id: str) -> dict[str, int]:
        return {
            "provider_calls": 2, "rate_limit_retries": 1,
            "rate_limit_exhaustions": 1,
        }


class FakeOrchestrator:
    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace

    async def run(self, task: Any) -> dict[str, Any]:
        task_dir = self.workspace / str(task.task_id)
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / "solution.py").write_text("def add(a, b): return a + b\n")
        return {
            "status": "completed",
            "retry_counts": {"coding": 1},
            "tool_observations": [{"success": True, "attempts": 1, "error_code": None}],
            "final_output": {"inference": {
                "consumed_tokens": 30, "input_tokens": 20, "output_tokens": 10,
                "provider_calls": 3, "transient_retries": 1,
            }},
        }


class FakeCodingAgent:
    async def run(self, _task: Any, tools: Any = None) -> dict[str, Any]:
        await tools.execute(
            "write_file", {"file_path": "solution.py", "content": "def add(a, b): return a + b\n"}
        )
        return {"summary": "implemented"}


def settings(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        workspace_dir=tmp_path,
        tool_max_calls_per_agent=10,
        tool_max_writes_per_agent=5,
        tool_max_commands_per_agent=2,
        tool_max_output_bytes_per_agent=100_000,
        tool_max_single_output_bytes=20_000,
    )


def stub_repository_verification(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    def prepare(task: Task, _workspace: Path) -> tuple[Task, Path]:
        task_dir = workspace / str(task.task_id)
        task_dir.mkdir(parents=True, exist_ok=False)
        return task, task_dir

    async def verify(
        _self: PairedAgentEvaluator, task: Task, _problem: dict[str, Any]
    ) -> tuple[dict[str, Any], FailureCategory]:
        solution = workspace / str(task.task_id) / "solution.py"
        if not solution.is_file():
            return {
                "passed": False,
                "timeout": False,
                "error_type": "missing_solution",
            }, FailureCategory.TOOL_ERROR
        passed = "return a + b" in solution.read_text(encoding="utf-8")
        return {
            "passed": passed,
            "timeout": False,
            "error_type": None if passed else "verification_failed",
        }, FailureCategory.NONE if passed else FailureCategory.VERIFICATION_FAILED

    monkeypatch.setattr("benchmarks.agent_eval_runner.prepare_repository_task", prepare)
    monkeypatch.setattr(PairedAgentEvaluator, "_verify_repository", verify)


@pytest.mark.asyncio
async def test_paired_runner_scores_tool_created_files_and_repairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub_repository_verification(monkeypatch, tmp_path)
    evaluator = PairedAgentEvaluator(
        settings=settings(tmp_path), llm=FakeLLM(),
        orchestrator=FakeOrchestrator(tmp_path), coding_agent=FakeCodingAgent(),
        cooldown_seconds=0,
    )
    results = await evaluator.run([PROBLEM])
    assert {item.variant for item in results} == set(EvaluationVariant)
    assert all(item.verified_success for item in results)
    multi = next(item for item in results if item.variant == EvaluationVariant.MULTI_AGENT)
    single = next(item for item in results if item.variant == EvaluationVariant.SINGLE_AGENT)
    assert multi.repair_attempts == 1
    assert multi.model_calls == 3
    assert single.tool_metrics.calls == 1
    assert single.tool_metrics.successes == 1


@pytest.mark.asyncio
async def test_baseline_without_write_tool_call_fails_honestly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class NoWriteAgent:
        async def run(self, _task: Any, tools: Any = None) -> dict[str, str]:
            return {"raw_output": "def add(a, b): return a + b"}

    stub_repository_verification(monkeypatch, tmp_path)
    evaluator = PairedAgentEvaluator(
        settings=settings(tmp_path), llm=FakeLLM(),
        orchestrator=FakeOrchestrator(tmp_path), coding_agent=NoWriteAgent(),
        cooldown_seconds=0,
    )
    results = await evaluator.run([PROBLEM])
    single = next(item for item in results if item.variant == EvaluationVariant.SINGLE_AGENT)
    assert not single.verified_success
    assert single.failure_category == FailureCategory.TOOL_ERROR
    assert single.subject_claimed_completion


@pytest.mark.asyncio
async def test_wrapped_baseline_rate_limit_stays_in_denominator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class WrappedFailureAgent:
        async def run(self, _task: Any, tools: Any = None) -> dict[str, str]:
            return {"error": "provider request failed", "agent": "coding"}

    stub_repository_verification(monkeypatch, tmp_path)
    evaluator = PairedAgentEvaluator(
        settings=settings(tmp_path), llm=ExhaustedLLM(),
        orchestrator=FakeOrchestrator(tmp_path), coding_agent=WrappedFailureAgent(),
        cooldown_seconds=0,
    )
    results = await evaluator.run([PROBLEM])
    single = next(item for item in results if item.variant == EvaluationVariant.SINGLE_AGENT)
    assert not single.verified_success
    assert single.failure_category == FailureCategory.MODEL_RATE_LIMIT
    assert single.rate_limit_exhausted
    report = build_report(
        results, suite_name="rate-limit", git_commit="abc",
        config_fingerprint="f", model_routes={},
    )
    assert report.aggregates[EvaluationVariant.SINGLE_AGENT].rate_limit_exhaustions == 1


def trial(task: str, variant: EvaluationVariant, success: bool, repairs: int = 0) -> TrialResult:
    return TrialResult(
        task_id=task, variant=variant, verified_success=success,
        subject_claimed_completion=True, lifecycle_status="completed",
        latency_ms=100 if success else 300,
        consumed_tokens=20, model_calls=2, repair_attempts=repairs,
        tool_metrics=ToolMetrics(calls=2, successes=1, denials=1),
    )


def test_report_math_and_pair_validation() -> None:
    results = [
        trial("a", EvaluationVariant.MULTI_AGENT, True, 1),
        trial("b", EvaluationVariant.MULTI_AGENT, False),
        trial("a", EvaluationVariant.SINGLE_AGENT, False),
        trial("b", EvaluationVariant.SINGLE_AGENT, False),
    ]
    report = build_report(
        results, suite_name="smoke", git_commit="abc",
        config_fingerprint="fingerprint", model_routes={},
    )
    multi = report.aggregates[EvaluationVariant.MULTI_AGENT]
    assert multi.task_success_rate == 0.5
    assert multi.attempted_repair_rate == 0.5
    assert multi.repair_recovery_rate == 1.0
    assert multi.tool_success_rate == 0.5
    assert report.paired_success_delta == 0.5

    with pytest.raises(ValueError, match="identical"):
        build_report(
            results[:-1], suite_name="bad", git_commit="abc",
            config_fingerprint="f", model_routes={},
        )
    with pytest.raises(ValueError, match="exactly one"):
        build_report(
            [*results, results[0]], suite_name="duplicate", git_commit="abc",
            config_fingerprint="f", model_routes={},
        )


def test_no_repairs_are_not_applicable_and_blocked_artifact_is_not_success() -> None:
    blocked = trial("a", EvaluationVariant.MULTI_AGENT, True)
    blocked.lifecycle_status = "blocked"
    blocked.subject_claimed_completion = False
    results = [blocked, trial("a", EvaluationVariant.SINGLE_AGENT, True)]
    report = build_report(
        results, suite_name="truthful", git_commit="abc",
        config_fingerprint="f", model_routes={},
    )
    multi = report.aggregates[EvaluationVariant.MULTI_AGENT]
    assert multi.artifact_pass_rate == 1.0
    assert multi.task_success_rate == 0.0
    assert multi.lifecycle_completion_rate == 0.0
    assert multi.unclaimed_verified_artifact_rate == 1.0
    assert multi.attempted_repair_rate == 0.0
    assert multi.repair_recovery_rate is None


@pytest.mark.asyncio
async def test_agent_stops_repeated_policy_denial() -> None:
    llm = MagicMock()
    llm.generate = AsyncMock(
        side_effect=[
            LLMResponse(
                content="", model="test", usage={}, cost_usd=0,
                tool_calls=[ToolCall(
                    tool_name="run_command",
                    arguments={"command": "python solution.py", "idempotency_key": "attempt-one"},
                )],
            ),
            LLMResponse(
                content="", model="test", usage={}, cost_usd=0,
                tool_calls=[ToolCall(
                    tool_name="run_command",
                    arguments={"command": "python solution.py", "idempotency_key": "attempt-two"},
                )],
            ),
        ]
    )
    tools = MagicMock()
    tools.get_schemas.return_value = []
    tools.execute = AsyncMock(return_value=ToolResult(
        tool_name="run_command", success=False, output=None, error="denied",
        metadata={"governance": {"error_code": "policy_denied"}},
    ))
    rag = MagicMock()
    rag.retrieve = AsyncMock(return_value=RAGContext(chunks=[], sources=[], scores=[]))
    agent = CodingAgent(llm, tools, rag)
    result = await agent.run(Task(title="repeat", description="write code"), tools=tools)
    assert result["error"] == "Agent repeated the same policy-denied action"
    assert llm.generate.await_count == 2
