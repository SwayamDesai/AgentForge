"""End-to-end invariants for the plan-code-review-test-repair graph."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.core.config import Settings
from src.core.models import Task, ToolResult
from src.orchestrator.graph import (
    OrchestrationCancelled,
    Orchestrator,
    _read_changed_context,
    _run_tests,
)
from src.orchestrator.planner import TaskPlanner, _default_plan
from src.core.run_models import PlanStep, WorkerType


def _orchestrator(root: Path, retries: int = 1, **overrides: Any) -> Orchestrator:
    settings = Settings(
        workspace_dir=root,
        memory_enabled=False,
        max_agent_retries=retries,
        # These gates have dedicated suites; keeping them out here isolates the
        # lifecycle invariants under test.
        **{"spec_enabled": False, **overrides},
    )
    return Orchestrator(settings, MagicMock(), MagicMock(), MagicMock())


def _passing_static_checks(commands: list[str] | None = None) -> dict[str, Any]:
    resolved = commands if commands is not None else ["python -m compileall -q app.py"]
    return {
        "commands": resolved,
        "results": [],
        "success": True,
        "exit_code": 0,
        "stdout": "",
        "stderr": "",
        "timed_out": False,
        "error": None,
        "backend": "docker",
        "duration_ms": 5,
        "failed_command": None,
    }


def _stub_static_checks(
    monkeypatch: pytest.MonkeyPatch, observations: list[dict[str, Any]] | None = None
) -> list[list[str]]:
    """Replace container-backed static checks with in-process observations."""
    seen: list[list[str]] = []
    queue = list(observations or [])

    async def run_static_checks(
        tools: Any, commands: list[str], timeout: int
    ) -> dict[str, Any]:
        seen.append(commands)
        if queue:
            return {**queue.pop(0), "commands": commands}
        return _passing_static_checks(commands)

    monkeypatch.setattr(
        "src.orchestrator.graph._run_static_checks", run_static_checks
    )
    return seen


def _passing_observation(command: str = "pytest -q") -> dict[str, Any]:
    return {
        "command": command,
        "success": True,
        "exit_code": 0,
        "timed_out": False,
        "stdout": "2 passed",
        "stderr": "",
        "error": None,
        "passed": 2,
        "failed": 0,
        "errors": 0,
        "backend": "docker",
        "container_id": "container-1",
        "image": "agentforge-executor:py312",
        "image_id": "sha256:test-image",
        "duration_ms": 12,
    }


def _install_typed_planner(orchestrator: Orchestrator) -> None:
    orchestrator.planner.plan = AsyncMock(
        side_effect=lambda task: [
            step.model_dump(mode="json") for step in _default_plan(task, orchestrator.settings)
        ]
    )


async def _write_code(task: Task, tools: Any = None) -> dict[str, Any]:
    assert tools is not None
    await tools.execute(
        "write_file",
        {"file_path": "solution.py", "content": "def answer() -> int:\n    return 42\n"},
    )
    await tools.execute(
        "write_file",
        {
            "file_path": "test_solution.py",
            "content": "from solution import answer\n\ndef test_answer():\n    assert answer() == 42\n",
        },
    )
    return {"summary": "Implemented", "files_created": []}


@pytest.mark.asyncio
async def test_lifecycle_orders_review_before_deterministic_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orchestrator = _orchestrator(tmp_path)
    _install_typed_planner(orchestrator)
    events: list[str] = []

    async def coding(task: Task, tools: Any = None) -> dict[str, Any]:
        events.append("coding")
        return await _write_code(task, tools)

    async def review(task: Task) -> dict[str, Any]:
        events.append("review")
        assert "solution.py" in task.description
        return {"approved": True, "comments": [], "summary": "Approved"}

    async def tests(tools: Any, command: str) -> dict[str, Any]:
        events.append("test")
        return _passing_observation(command)

    async def static_checks(
        tools: Any, commands: list[str], timeout: int
    ) -> dict[str, Any]:
        events.append("checks")
        return _passing_static_checks(commands)

    orchestrator.coding_agent.run = AsyncMock(side_effect=coding)
    orchestrator.review_agent.run = AsyncMock(side_effect=review)
    monkeypatch.setattr("src.orchestrator.graph._run_tests", tests)
    monkeypatch.setattr("src.orchestrator.graph._run_static_checks", static_checks)

    result = await orchestrator.run(Task(title="Implement", description="Add answer"))

    assert result["status"] == "completed"
    assert events[0] == "coding" and events[-1] == "test"
    # Deterministic checks must run before any model review call.
    assert events.index("checks") < events.index("review")
    assert events.index("review") < events.index("test")
    output = result["final_output"]
    assert output["terminal_decision"]["status"] == "completed"
    # Every step that ran succeeded; the specification gate is disabled in this
    # suite and is therefore recorded as skipped rather than silently passed.
    by_worker = {step["worker"]: step["status"] for step in output["plan"]}
    assert by_worker["spec"] == "skipped"
    # The security scan is opt-in, so it is absent from the plan entirely rather
    # than planned and then never executed.
    assert "security" not in by_worker
    assert all(
        status == "succeeded"
        for worker, status in by_worker.items()
        if worker != "spec"
    )
    assert output["artifact_digest"]
    action_ids = {item["action_id"] for item in output["actions"]}
    assert all(item["produced_by_action_id"] in action_ids for item in output["artifacts"])
    assert all(item["action_id"] in action_ids for item in output["evidence"])
    assert all(item["status"] == "verified" for item in output["acceptance_criteria"])
    assert all(item["description"] for item in output["acceptance_criteria"])
    assert {item["path"] for item in output["changed_files"]} == {
        "solution.py",
        "test_solution.py",
    }
    tool_observations = output["tool_observations"]
    assert tool_observations
    assert all(
        item["task_id"] == str(result["run"]["task_id"])
        and item["actor"] in {"implementer", "supervisor_read", "verifier"}
        and item["tool_name"]
        and item["call_id"]
        and isinstance(item["success"], bool)
        for item in tool_observations
    )
    embedded = [
        item
        for action in output["actions"]
        for key in ("tool_observations", "context_tool_observations")
        for item in action["observation"]["data"].get(key, [])
    ]
    assert {item["call_id"] for item in embedded} == {
        item["call_id"] for item in tool_observations
    }


@pytest.mark.asyncio
async def test_cancellation_at_graph_boundary_retains_resumable_checkpoint(
    tmp_path: Path,
) -> None:
    orchestrator = _orchestrator(tmp_path)
    _install_typed_planner(orchestrator)
    task = Task(title="Interrupt", description="Add answer")
    cancellation_requested = False

    async def progress(_: dict[str, Any]) -> None:
        nonlocal cancellation_requested
        cancellation_requested = True

    async def cancelled() -> bool:
        return cancellation_requested

    with pytest.raises(OrchestrationCancelled):
        await orchestrator.run(
            task,
            progress_callback=progress,
            cancellation_check=cancelled,
        )

    assert await orchestrator.has_checkpoint(str(task.task_id)) is True
    assert await orchestrator.has_resumable_checkpoint(str(task.task_id)) is True


@pytest.mark.asyncio
async def test_missing_structured_container_evidence_fails_closed() -> None:
    tools = MagicMock()
    tools.execute = AsyncMock(
        return_value=ToolResult(
            tool_name="run_command", success=True, output="2 passed", error=None
        )
    )

    result = await _run_tests(tools, "pytest -q")

    assert result["success"] is False
    assert result["exit_code"] is None


@pytest.mark.asyncio
async def test_non_docker_command_evidence_cannot_verify_code() -> None:
    tools = MagicMock()
    tools.execute = AsyncMock(
        return_value=ToolResult(
            tool_name="run_command",
            success=True,
            output={
                "exit_code": 0,
                "timed_out": False,
                "stdout": "2 passed",
                "stderr": "",
                "backend": "host",
                "image": "",
            },
            error=None,
        )
    )

    result = await _run_tests(tools, "pytest -q")

    assert result["success"] is False


@pytest.mark.asyncio
async def test_review_context_fails_instead_of_silently_truncating(tmp_path: Path) -> None:
    tools = MagicMock()
    tools.execute = AsyncMock(
        return_value=ToolResult(
            tool_name="read_file", success=True, output="x" * 31_000, error=None
        )
    )
    changes = [
        {
            "path": "large.py",
            "operation": "created",
            "before_sha256": None,
            "after_sha256": "a" * 64,
        }
    ]

    context = await _read_changed_context(tools, changes, tmp_path, "unversioned")

    assert context == ""


@pytest.mark.asyncio
async def test_artifact_change_during_review_invalidates_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orchestrator = _orchestrator(tmp_path, retries=0)
    _install_typed_planner(orchestrator)
    _stub_static_checks(monkeypatch)
    task = Task(title="Digest", description="Add answer")
    orchestrator.coding_agent.run = AsyncMock(side_effect=_write_code)

    async def mutating_review(review_task: Task) -> dict[str, Any]:
        workspace = tmp_path / str(task.task_id)
        (workspace / "solution.py").write_text("TAMPERED = True\n", encoding="utf-8")
        return {"approved": True, "comments": [], "summary": "Approved"}

    orchestrator.review_agent.run = AsyncMock(side_effect=mutating_review)

    result = await orchestrator.run(task)

    assert result["status"] == "failed"
    assert "changed during code review" in result["error"]


@pytest.mark.asyncio
async def test_the_plan_is_deterministic_and_costs_no_inference() -> None:
    """The topology is fixed, so a model cannot change it and is not asked to."""
    llm = MagicMock()
    llm.generate = AsyncMock(side_effect=AssertionError("the planner must not infer"))
    planner = TaskPlanner(Settings(), llm)

    task = Task(title="Plan", description="Implement safely")
    raw_plan = await planner.plan(task)
    plan = [PlanStep.model_validate(item) for item in raw_plan]

    llm.generate.assert_not_awaited()
    assert [item.worker for item in plan] == [
        WorkerType.SPEC,
        WorkerType.IMPLEMENTER,
        WorkerType.STATIC_CHECKER,
        WorkerType.REVIEWER,
        WorkerType.VERIFIER,
    ]
    assert plan[0].depends_on == []
    assert plan[1].depends_on == [plan[0].step_id]
    assert plan[2].depends_on == [plan[1].step_id]
    assert plan[3].depends_on == [plan[2].step_id]
    assert plan[-1].depends_on == [plan[3].step_id]


@pytest.mark.asyncio
async def test_the_security_step_is_planned_only_when_the_scan_is_enabled() -> None:
    """An unplanned gate is honest; a planned one that never runs is not."""
    planner = TaskPlanner(Settings(security_scan_enabled=True), MagicMock())

    raw_plan = await planner.plan(Task(title="Plan", description="Implement safely"))
    plan = [PlanStep.model_validate(item) for item in raw_plan]
    workers = [item.worker for item in plan]

    assert workers.index(WorkerType.SECURITY) == len(workers) - 2
    security = plan[-2]
    # The scan runs in the checks step, so it depends on the code, and the
    # verifier waits for both the review and the scan.
    assert security.depends_on == [plan[1].step_id]
    assert set(plan[-1].depends_on) == {plan[3].step_id, security.step_id}


@pytest.mark.asyncio
async def test_test_failure_is_supplied_to_bounded_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orchestrator = _orchestrator(tmp_path, retries=1)
    _install_typed_planner(orchestrator)
    _stub_static_checks(monkeypatch)
    coding_descriptions: list[str] = []
    coding_attempt = 0

    async def coding(task: Task, tools: Any = None) -> dict[str, Any]:
        nonlocal coding_attempt
        coding_attempt += 1
        coding_descriptions.append(task.description)
        assert tools is not None
        await tools.execute(
            "write_file",
            {
                "file_path": "solution.py",
                "content": f"def answer():\n    return {41 + coding_attempt}\n",
            },
        )
        if coding_attempt == 1:
            await tools.execute(
                "write_file",
                {
                    "file_path": "test_solution.py",
                    "content": (
                        "from solution import answer\n\n\n"
                        "def test_answer():\n    assert answer() == 42\n"
                    ),
                },
            )
        return {"summary": "attempt"}

    orchestrator.coding_agent.run = AsyncMock(side_effect=coding)
    orchestrator.review_agent.run = AsyncMock(
        return_value={"approved": True, "comments": [], "summary": "Approved"}
    )
    observations = [
        {
            **_passing_observation(),
            "success": False,
            "exit_code": 1,
            "stdout": "FAILED test_answer",
            "stderr": "assert 41 == 42",
            "error": "Command exited with code 1",
        },
        _passing_observation(),
    ]

    async def tests(tools: Any, command: str) -> dict[str, Any]:
        return {**observations.pop(0), "command": command}

    monkeypatch.setattr("src.orchestrator.graph._run_tests", tests)

    result = await orchestrator.run(Task(title="Repair", description="Return 42"))

    assert result["status"] == "completed"
    assert result["retry_counts"] == {"coding": 1}
    assert "assert 41 == 42" in coding_descriptions[1]

    output = result["final_output"]
    coding_actions = [
        action
        for action in output["actions"]
        if action["observation"]["data"].get("touched_paths")
    ]
    assert len(coding_actions) == 2
    artifacts = {item["path"]: item for item in output["artifacts"]}
    assert (
        artifacts["test_solution.py"]["produced_by_action_id"]
        == coding_actions[0]["action_id"]
    )
    assert (
        artifacts["solution.py"]["produced_by_action_id"]
        == coding_actions[1]["action_id"]
    )


@pytest.mark.asyncio
async def test_verification_mutation_blocks_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orchestrator = _orchestrator(tmp_path, retries=0)
    _install_typed_planner(orchestrator)
    _stub_static_checks(monkeypatch)
    orchestrator.coding_agent.run = AsyncMock(side_effect=_write_code)
    orchestrator.review_agent.run = AsyncMock(
        return_value={"approved": True, "comments": [], "summary": "Approved"}
    )
    task = Task(title="Mutation", description="Add answer")

    async def mutating_test(tools: Any, command: str) -> dict[str, Any]:
        # Simulate a compromised/misbehaving backend that mutates the mounted
        # worktree outside the verifier's governed tool capability.
        (tmp_path / str(task.task_id) / "solution.py").write_text("BROKEN = True\n")
        return _passing_observation(command)

    monkeypatch.setattr("src.orchestrator.graph._run_tests", mutating_test)

    result = await orchestrator.run(task)

    assert result["status"] == "blocked"
    assert result["final_output"] is None
