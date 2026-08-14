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


def _orchestrator(root: Path, retries: int = 1, **overrides: Any) -> Orchestrator:
    settings = Settings(
        workspace_dir=root,
        memory_enabled=False,
        max_agent_retries=retries,
        spec_enabled=False,
        **overrides,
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
            step.model_dump(mode="json") for step in _default_plan(task, orchestrator.settings)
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
        if any("bandit" in command for command in commands):
            return _static_result(commands=commands)
        events.append("checks")
        return {**static_results.pop(0), "commands": commands}

    async def tests(tools: Any, command: str) -> dict[str, Any]:
        events.append("test")
        return _passing_test(command)

    orchestrator.coding_agent.run = AsyncMock(side_effect=coding)
    orchestrator.review_agent.run = AsyncMock(side_effect=review)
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
            step.model_dump(mode="json") for step in _default_plan(task, orchestrator.settings)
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
        if any("bandit" in command for command in commands):
            return _static_result(commands=commands)
        return {**static_results.pop(0), "commands": commands}

    orchestrator.coding_agent.run = AsyncMock(side_effect=coding)
    orchestrator.review_agent.run = AsyncMock(
        return_value={"approved": True, "comments": [], "summary": "Approved"}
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

    # 4 attempts x 4 commands, plus the specification gate's two observations.
    assert orchestrator._verifier_command_budget() == 18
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


# ── Deterministic security scanning ───────────────────────────────────────────


def test_the_security_scan_targets_only_the_changed_files(tmp_path: Path) -> None:
    """A repository's pre-existing findings must not block an unrelated change."""
    from src.orchestrator.graph import _security_scan_plan

    commands = _security_scan_plan(
        ["app/service.py"],
        Settings(workspace_dir=tmp_path, security_scan_enabled=True),
    )

    assert all(command.endswith("app/service.py") for command in commands)
    # Severity pass, then a dedicated pass for hardcoded credentials, which
    # bandit scores as low severity but which matter most in generated code.
    assert commands[0] == (
        "bandit -q -ll -i --ignore-nosec --skip B101 app/service.py"
    )
    assert commands[1] == (
        "bandit -q --ignore-nosec -t B105,B106,B107 app/service.py"
    )


def test_a_reported_but_unenforced_finding_is_unknown_not_passed(
    tmp_path: Path,
) -> None:
    """Not blocking on a finding must not be recorded as a clean scan."""
    from src.orchestrator.graph import _interpret_security_scan, _security_result

    observation = _interpret_security_scan(
        {
            "commands": ["bandit -q -ll a.py"],
            "success": False,
            "exit_code": 1,
            "stdout": "Issue: [B602] Severity: High",
            "stderr": "",
            "timed_out": False,
        },
        skip_reason=None,
        checked=["a.py"],
        skipped=[],
        blocking=False,
    )

    assert observation["success"] is True
    assert observation["reported_findings"] is True
    # The gate lets the run continue, but the evidence does not claim it is clean.
    assert _security_result(observation).value == "unknown"


def test_no_python_change_needs_no_security_scan(tmp_path: Path) -> None:
    from src.orchestrator.graph import _security_scan_plan, _security_skip_reason

    settings = Settings(workspace_dir=tmp_path, security_scan_enabled=True)
    assert _security_scan_plan([], settings) == []
    assert _security_skip_reason([], [], settings) == "no_changed_python_artifacts"
    assert (
        _security_skip_reason([], ["a.py"], Settings(
            workspace_dir=tmp_path, security_scan_enabled=False
        ))
        == "disabled_by_configuration"
    )


def test_the_security_command_satisfies_the_execution_policy() -> None:
    """The scan runs through the same allowlist as every other command."""
    from src.tools.governance import command_policy_error
    from src.orchestrator.graph import _security_scan_plan

    commands = _security_scan_plan(
        ["src/app.py", "src/util.py"], Settings(security_scan_enabled=True)
    )

    assert commands
    assert command_policy_error(commands[0]) is None


@pytest.mark.asyncio
async def test_a_security_finding_blocks_completion_and_reaches_the_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Security is evidence now: a scanner exit code decides, not an opinion."""
    orchestrator = _orchestrator(tmp_path, retries=0, security_scan_enabled=True)
    orchestrator.planner.plan = AsyncMock(
        side_effect=lambda task: [
            step.model_dump(mode="json") for step in _default_plan(task, orchestrator.settings)
        ]
    )

    async def coding(task: Task, tools: Any = None, **kwargs: Any) -> dict[str, Any]:
        await tools.execute(
            "write_file",
            {"file_path": "solution.py", "content": "import os\nos.system('ls')\n"},
        )
        return {"summary": "done"}

    orchestrator.coding_agent.run = AsyncMock(side_effect=coding)
    orchestrator.review_agent.run = AsyncMock(
        return_value={"approved": True, "comments": [], "summary": "Approved"}
    )
    run_tests = AsyncMock()

    async def checks(tools: Any, commands: list[str], timeout: int) -> dict[str, Any]:
        if any("bandit" in command for command in commands):
            return _static_result(
                commands=commands,
                success=False,
                exit_code=1,
                stdout="Issue: [B605:start_process_with_a_shell] Severity: High",
                failed_command=commands[0],
            )
        return _static_result(commands=commands)

    monkeypatch.setattr("src.orchestrator.graph._run_static_checks", checks)
    monkeypatch.setattr("src.orchestrator.graph._run_tests", run_tests)

    result = await orchestrator.run(Task(title="Unsafe", description="run a command"))

    assert result["status"] == "blocked"
    assert "Security scan failed" in result["error"] or "bandit" in result["error"]
    # Verification never ran: the deterministic gate stopped it first.
    run_tests.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_clean_scan_is_recorded_as_required_verified_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orchestrator = _orchestrator(tmp_path, retries=0, security_scan_enabled=True)
    orchestrator.planner.plan = AsyncMock(
        side_effect=lambda task: [
            step.model_dump(mode="json") for step in _default_plan(task, orchestrator.settings)
        ]
    )

    async def coding(task: Task, tools: Any = None, **kwargs: Any) -> dict[str, Any]:
        await tools.execute(
            "write_file", {"file_path": "solution.py", "content": "VALUE = 1\n"}
        )
        return {"summary": "done"}

    orchestrator.coding_agent.run = AsyncMock(side_effect=coding)
    orchestrator.review_agent.run = AsyncMock(
        return_value={"approved": True, "comments": [], "summary": "Approved"}
    )
    monkeypatch.setattr(
        "src.orchestrator.graph._run_static_checks",
        AsyncMock(side_effect=lambda tools, commands, timeout: _static_result(commands=commands)),
    )
    monkeypatch.setattr(
        "src.orchestrator.graph._run_tests",
        AsyncMock(side_effect=lambda tools, command, *a, **k: _passing_test(command)),
    )

    result = await orchestrator.run(Task(title="Clean", description="add a value"))

    assert result["status"] == "completed"
    output = result["final_output"]
    security_evidence = next(
        item for item in output["evidence"] if item["kind"] == "security"
    )
    assert security_evidence["result"] == "passed"
    assert "bandit" in security_evidence["subject"]
    criterion = next(
        item
        for item in output["acceptance_criteria"]
        if "deterministic security scan" in item["description"]
    )
    assert criterion["required"] is True
    assert criterion["status"] == "verified"


@pytest.mark.asyncio
async def test_a_disabled_scan_leaves_no_gate_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Off means absent: no scan command, no evidence, no acceptance criterion.

    The alternative — recording an UNKNOWN security verdict for every run —
    would make a switched-off gate indistinguishable from one that ran and could
    not decide, and would attach an unresolved risk to every completed run.
    """
    orchestrator = _orchestrator(tmp_path, retries=0)
    assert orchestrator.settings.security_scan_enabled is False
    orchestrator.planner.plan = AsyncMock(
        side_effect=lambda task: [
            step.model_dump(mode="json")
            for step in _default_plan(task, orchestrator.settings)
        ]
    )
    issued: list[str] = []

    async def coding(task: Task, tools: Any = None, **kwargs: Any) -> dict[str, Any]:
        await tools.execute(
            "write_file", {"file_path": "solution.py", "content": "VALUE = 1\n"}
        )
        return {"summary": "done"}

    async def checks(tools: Any, commands: list[str], timeout: int) -> dict[str, Any]:
        issued.extend(commands)
        return _static_result(commands=commands)

    orchestrator.coding_agent.run = AsyncMock(side_effect=coding)
    orchestrator.review_agent.run = AsyncMock(
        return_value={"approved": True, "comments": [], "summary": "Approved"}
    )
    monkeypatch.setattr("src.orchestrator.graph._run_static_checks", checks)
    monkeypatch.setattr(
        "src.orchestrator.graph._run_tests",
        AsyncMock(side_effect=lambda tools, command, *a, **k: _passing_test(command)),
    )

    result = await orchestrator.run(Task(title="Clean", description="add a value"))

    assert result["status"] == "completed"
    output = result["final_output"]
    assert not any("bandit" in command for command in issued)
    assert not any(item["kind"] == "security" for item in output["evidence"])
    assert not any(
        "security scan" in item["description"]
        for item in output["acceptance_criteria"]
    )
    assert not any(step["worker"] == "security" for step in output["plan"])
    # And the absence is not laundered into a risk-free run report either way.
    assert not any(
        "security" in risk["description"].lower()
        for risk in output["terminal_decision"]["unresolved_risks"]
    )
