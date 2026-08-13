"""The deterministic static-check gate runs before any model review call."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.core.config import Settings
from src.core.models import Task, ToolResult
from src.orchestrator.graph import (
    Orchestrator,
    _run_static_checks,
    _static_check_plan,
)
from src.orchestrator.planner import _default_plan


def _orchestrator(root: Path, retries: int = 1) -> Orchestrator:
    settings = Settings(
        workspace_dir=root,
        memory_enabled=False,
        max_agent_retries=retries,
        spec_enabled=False,
        localizer_enabled=False,
    )
    return Orchestrator(settings, MagicMock(), MagicMock(), MagicMock())


def _static_result(**overrides: Any) -> dict[str, Any]:
    result = {
        "commands": ["python -m compileall -q solution.py"],
        "results": [],
        "success": True,
        "exit_code": 0,
        "stdout": "",
        "stderr": "",
        "timed_out": False,
        "error": None,
        "backend": "docker",
        "duration_ms": 6,
        "failed_command": None,
    }
    result.update(overrides)
    return result


def _passing_test(command: str = "pytest -q") -> dict[str, Any]:
    return {
        "command": command,
        "success": True,
        "exit_code": 0,
        "timed_out": False,
        "stdout": "1 passed",
        "stderr": "",
        "error": None,
        "passed": 1,
        "failed": 0,
        "errors": 0,
        "backend": "docker",
        "container_id": "container-1",
        "image": "agentforge-executor:py312",
        "image_id": "sha256:test-image",
        "duration_ms": 9,
    }


@pytest.mark.asyncio
async def test_failed_static_check_repairs_without_spending_a_review_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orchestrator = _orchestrator(tmp_path, retries=1)
    orchestrator.planner.plan = AsyncMock(
        side_effect=lambda task: [
            step.model_dump(mode="json") for step in _default_plan(task)
        ]
    )
    events: list[str] = []
    attempt = 0

    async def coding(task: Task, tools: Any = None) -> dict[str, Any]:
        nonlocal attempt
        attempt += 1
        events.append(f"coding:{attempt}")
        await tools.execute(
            "write_file",
            {"file_path": "solution.py", "content": f"VALUE = {attempt}\n"},
        )
        return {"summary": "attempt"}

    async def review(task: Task) -> dict[str, Any]:
        events.append("review")
        return {"approved": True, "comments": [], "summary": "Approved"}

    async def security(task: Task) -> dict[str, Any]:
        events.append("security")
        return {"passed": True, "findings": [], "summary": "Passed"}

    static_results = [
        _static_result(
            success=False,
            exit_code=1,
            stderr="SyntaxError: invalid syntax",
            failed_command="python -m compileall -q solution.py",
        ),
        _static_result(),
    ]

    async def static_checks(
        tools: Any, commands: list[str], timeout: int
    ) -> dict[str, Any]:
        events.append("checks")
        return {**static_results.pop(0), "commands": commands}

    async def tests(tools: Any, command: str) -> dict[str, Any]:
        events.append("test")
        return _passing_test(command)

    orchestrator.coding_agent.run = AsyncMock(side_effect=coding)
    orchestrator.review_agent.run = AsyncMock(side_effect=review)
    orchestrator.security_agent.run = AsyncMock(side_effect=security)
    monkeypatch.setattr("src.orchestrator.graph._run_static_checks", static_checks)
    monkeypatch.setattr("src.orchestrator.graph._run_tests", tests)

    result = await orchestrator.run(Task(title="Checks", description="Add a value"))

    assert result["status"] == "completed"
    assert result["retry_counts"] == {"coding": 1}
    # The first attempt failed a free check, so no review or security call was
    # made for it: the repair happened before any model spend.
    assert events == [
        "coding:1",
        "checks",
        "coding:2",
        "checks",
        "review",
        "security",
        "test",
    ]
    output = result["final_output"]
    assert output["static_checks"]["success"] is True
    assert "lint" in {item["kind"] for item in output["evidence"]}
    criterion = next(
        item
        for item in output["acceptance_criteria"]
        if item["verification_method"] == "command"
    )
    assert criterion["status"] == "verified"
    assert criterion["evidence_ids"]


@pytest.mark.asyncio
async def test_static_check_failure_text_reaches_the_repair_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orchestrator = _orchestrator(tmp_path, retries=1)
    orchestrator.planner.plan = AsyncMock(
        side_effect=lambda task: [
            step.model_dump(mode="json") for step in _default_plan(task)
        ]
    )
    descriptions: list[str] = []
    attempt = 0

    async def coding(task: Task, tools: Any = None) -> dict[str, Any]:
        nonlocal attempt
        attempt += 1
        descriptions.append(task.description)
        await tools.execute(
            "write_file",
            {"file_path": "solution.py", "content": f"VALUE = {attempt}\n"},
        )
        return {"summary": "attempt"}

    static_results = [
        _static_result(
            success=False,
            exit_code=1,
            stderr="solution.py:1: E999 SyntaxError: invalid syntax",
            failed_command="ruff check --no-cache solution.py",
        ),
        _static_result(),
    ]

    async def static_checks(
        tools: Any, commands: list[str], timeout: int
    ) -> dict[str, Any]:
        return {**static_results.pop(0), "commands": commands}

    orchestrator.coding_agent.run = AsyncMock(side_effect=coding)
    orchestrator.review_agent.run = AsyncMock(
        return_value={"approved": True, "comments": [], "summary": "Approved"}
    )
    orchestrator.security_agent.run = AsyncMock(
        return_value={"passed": True, "findings": [], "summary": "Passed"}
    )
    monkeypatch.setattr("src.orchestrator.graph._run_static_checks", static_checks)
    monkeypatch.setattr(
        "src.orchestrator.graph._run_tests",
        AsyncMock(side_effect=lambda tools, command: _passing_test(command)),
    )

    result = await orchestrator.run(Task(title="Feedback", description="Add a value"))

    assert result["status"] == "completed"
    assert "E999 SyntaxError" in descriptions[1]
    assert "ruff check" in descriptions[1]


def test_static_check_plan_targets_only_safe_changed_python_files(
    tmp_path: Path,
) -> None:
    settings = Settings(workspace_dir=tmp_path)
    changes = [
        {"path": "app/service.py", "operation": "modified"},
        {"path": "README.md", "operation": "modified"},
        {"path": "app/removed.py", "operation": "deleted"},
        {"path": "app/we ird;name.py", "operation": "created"},
    ]

    commands, checked, skipped = _static_check_plan(changes, tmp_path, settings)

    assert checked == ["app/service.py"]
    assert skipped == ["app/we ird;name.py"]
    assert commands == ["python -m compileall -q app/service.py"]


def test_lint_runs_only_when_the_repository_configures_ruff(tmp_path: Path) -> None:
    settings = Settings(workspace_dir=tmp_path)
    changes = [{"path": "app.py", "operation": "created"}]

    commands, _, _ = _static_check_plan(changes, tmp_path, settings)
    assert all("ruff" not in command for command in commands)

    (tmp_path / "pyproject.toml").write_text(
        "[tool.ruff]\nline-length = 100\n", encoding="utf-8"
    )
    commands, _, _ = _static_check_plan(changes, tmp_path, settings)
    assert commands[-1] == "ruff check --no-cache --force-exclude app.py"


def test_static_check_plan_reports_paths_it_could_not_check(tmp_path: Path) -> None:
    settings = Settings(workspace_dir=tmp_path, static_check_max_paths=1)
    changes = [
        {"path": "a.py", "operation": "created"},
        {"path": "b.py", "operation": "created"},
    ]

    commands, checked, skipped = _static_check_plan(changes, tmp_path, settings)

    assert checked == ["a.py"]
    assert skipped == ["b.py"]
    assert commands == ["python -m compileall -q a.py"]


def test_no_python_change_needs_no_command(tmp_path: Path) -> None:
    settings = Settings(workspace_dir=tmp_path)

    commands, checked, skipped = _static_check_plan(
        [{"path": "docs/guide.md", "operation": "created"}], tmp_path, settings
    )

    assert (commands, checked, skipped) == ([], [], [])


def test_disabled_checks_are_reported_as_skipped_not_as_a_pass(
    tmp_path: Path,
) -> None:
    from src.orchestrator.graph import _static_check_skip_reason

    settings = Settings(workspace_dir=tmp_path, static_check_enabled=False)
    changes = [{"path": "app.py", "operation": "created"}]

    commands, checked, _ = _static_check_plan(changes, tmp_path, settings)

    assert commands == []
    assert (
        _static_check_skip_reason(commands, checked, settings)
        == "disabled_by_configuration"
    )
    assert (
        _static_check_skip_reason([], [], Settings(workspace_dir=tmp_path))
        == "no_changed_python_artifacts"
    )
    assert (
        _static_check_skip_reason(["python -m compileall -q a.py"], ["a.py"], settings)
        is None
    )


def test_configured_check_timeout_cannot_exceed_the_tool_contract() -> None:
    """A configurable timeout the tool would reject is a misconfiguration trap."""
    from pydantic import ValidationError

    from src.tools.governance import RunCommandArgs

    contract_max = RunCommandArgs.model_fields["timeout"].metadata[-1].le
    assert Settings().static_check_timeout_seconds <= contract_max
    assert (
        Settings(static_check_timeout_seconds=contract_max).static_check_timeout_seconds
        == contract_max
    )
    with pytest.raises(ValidationError):
        Settings(static_check_timeout_seconds=contract_max + 1)


def test_verifier_command_budget_covers_every_deterministic_gate(
    tmp_path: Path,
) -> None:
    """Each attempt needs a compile check, a lint check and a test command."""
    orchestrator = _orchestrator(tmp_path, retries=3)

    # 4 attempts x 3 commands, plus the specification gate's two observations.
    assert orchestrator._verifier_command_budget() == 14
    # A single attempt needs less than the per-agent default, which then wins.
    assert (
        _orchestrator(tmp_path, retries=0)._verifier_command_budget()
        == Settings().tool_max_commands_per_agent
    )


@pytest.mark.asyncio
async def test_static_checks_require_container_execution_evidence() -> None:
    tools = MagicMock()
    tools.execute = AsyncMock(
        return_value=ToolResult(
            tool_name="run_command",
            success=True,
            output={
                "exit_code": 0,
                "timed_out": False,
                "stdout": "",
                "stderr": "",
                "backend": "host",
                "image": "",
            },
            error=None,
        )
    )

    observation = await _run_static_checks(tools, ["python -m compileall -q a.py"], 60)

    assert observation["success"] is False


@pytest.mark.asyncio
async def test_static_checks_stop_at_the_first_failing_command() -> None:
    tools = MagicMock()
    outputs = [
        {
            "exit_code": 1,
            "timed_out": False,
            "stdout": "",
            "stderr": "SyntaxError",
            "backend": "docker",
            "image": "agentforge-executor:py312",
        },
    ]
    tools.execute = AsyncMock(
        side_effect=lambda name, args: ToolResult(
            tool_name=name, success=True, output=outputs.pop(0), error=None
        )
    )

    observation = await _run_static_checks(
        tools, ["python -m compileall -q a.py", "ruff check --no-cache a.py"], 60
    )

    assert observation["success"] is False
    assert observation["failed_command"] == "python -m compileall -q a.py"
    assert tools.execute.await_count == 1
