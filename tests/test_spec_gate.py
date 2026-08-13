"""The specification gate makes completion mean "the requested behavior works"."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.core.config import Settings
from src.core.models import Task
from src.orchestrator.graph import (
    Orchestrator,
    _spec_authoring_error,
    _spec_failure_error,
    _spec_test_command,
)
from src.orchestrator.planner import _default_plan


def _orchestrator(root: Path, retries: int = 0, **overrides: Any) -> Orchestrator:
    settings = Settings(
        workspace_dir=root,
        memory_enabled=False,
        max_agent_retries=retries,
        **overrides,
    )
    orchestrator = Orchestrator(settings, MagicMock(), MagicMock(), MagicMock())
    orchestrator.planner.plan = AsyncMock(
        side_effect=lambda task: [
            step.model_dump(mode="json") for step in _default_plan(task)
        ]
    )
    orchestrator.review_agent.run = AsyncMock(
        return_value={"approved": True, "comments": [], "summary": "Approved"}
    )
    orchestrator.security_agent.run = AsyncMock(
        return_value={"passed": True, "findings": [], "summary": "Passed"}
    )
    return orchestrator


def _container_result(exit_code: int, command: str = "python -m pytest -q") -> dict[str, Any]:
    return {
        "command": command,
        "success": exit_code == 0,
        "exit_code": exit_code,
        "timed_out": False,
        "stdout": "1 passed" if exit_code == 0 else "1 failed",
        "stderr": "",
        "error": None if exit_code == 0 else "Command exited with code 1",
        "passed": 1 if exit_code == 0 else 0,
        "failed": 0 if exit_code == 0 else 1,
        "errors": 0,
        "backend": "docker",
        "container_id": "container-1",
        "image": "agentforge-executor:py312",
        "image_id": "sha256:test-image",
        "duration_ms": 8,
    }


def _passing_static(commands: list[str]) -> dict[str, Any]:
    return {
        "commands": commands,
        "results": [],
        "success": True,
        "exit_code": 0,
        "stdout": "",
        "stderr": "",
        "timed_out": False,
        "error": None,
        "backend": "docker",
        "duration_ms": 3,
        "failed_command": None,
    }


def _spec_writer(behavior: str = "answer() returns 42") -> Any:
    async def write_spec(task: Task, tools: Any = None) -> dict[str, Any]:
        await tools.execute(
            "write_file",
            {
                "file_path": "tests/test_answer.py",
                "content": (
                    "from solution import answer\n\n\n"
                    "def test_answer():\n    assert answer() == 42\n"
                ),
            },
        )
        return {
            "type": "spec_output",
            "underspecified": None,
            "test_path": "tests/test_answer.py",
            "test_command": "python -m pytest -q tests/test_answer.py",
            "behavior": behavior,
        }

    return write_spec


@pytest.mark.asyncio
async def test_completion_requires_a_test_that_failed_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orchestrator = _orchestrator(tmp_path)
    orchestrator.spec_agent.run = AsyncMock(side_effect=_spec_writer())
    prompts: list[str] = []

    async def coding(task: Task, tools: Any = None) -> dict[str, Any]:
        prompts.append(task.description)
        await tools.execute(
            "write_file",
            {"file_path": "solution.py", "content": "def answer():\n    return 42\n"},
        )
        return {"summary": "implemented"}

    orchestrator.coding_agent.run = AsyncMock(side_effect=coding)
    # The acceptance test fails before the change and passes after it; the
    # repository suite passes throughout.
    spec_runs = 0

    async def run_tests(tools: Any, command: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal spec_runs
        if command == "python -m pytest -q tests/test_answer.py":
            spec_runs += 1
            return _container_result(1 if spec_runs == 1 else 0, command)
        return _container_result(0, command)

    monkeypatch.setattr("src.orchestrator.graph._run_tests", run_tests)
    monkeypatch.setattr(
        "src.orchestrator.graph._run_static_checks",
        AsyncMock(side_effect=lambda tools, commands, timeout: _passing_static(commands)),
    )

    result = await orchestrator.run(Task(title="Answer", description="answer() -> 42"))

    assert result["status"] == "completed"
    output = result["final_output"]
    assert output["spec"]["test_path"] == "tests/test_answer.py"
    assert output["spec"]["observed_exit_code"] == 1
    # The behavior contract and the authored test reach the implementer.
    assert "answer() returns 42" in prompts[0]
    assert "tests/test_answer.py" in prompts[0]
    # The gate is closed red -> green: it was observed failing, then passing.
    assert spec_runs == 2
    spec_evidence = [item for item in output["evidence"] if item["kind"] == "spec"]
    assert len(spec_evidence) == 1
    assert spec_evidence[0]["result"] == "passed"
    assert "passes after it" in spec_evidence[0]["summary"]
    spec_criterion = next(
        item
        for item in output["acceptance_criteria"]
        if "failing before the change" in item["description"]
    )
    assert spec_criterion["status"] == "verified"
    assert spec_criterion["evidence_ids"] == [spec_evidence[0]["evidence_id"]]
    # The authored test is an artifact with real provenance.
    artifacts = {item["path"] for item in output["artifacts"]}
    assert {"tests/test_answer.py", "solution.py"} <= artifacts


@pytest.mark.asyncio
async def test_a_test_that_already_passes_blocks_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If it passes before the change, it does not capture the request."""
    orchestrator = _orchestrator(tmp_path)
    orchestrator.spec_agent.run = AsyncMock(side_effect=_spec_writer())
    orchestrator.coding_agent.run = AsyncMock()
    monkeypatch.setattr(
        "src.orchestrator.graph._run_tests",
        AsyncMock(side_effect=lambda tools, command, *a, **k: _container_result(0, command)),
    )

    result = await orchestrator.run(Task(title="NoOp", description="answer() -> 42"))

    assert result["status"] == "blocked"
    assert "already passes" in result["error"]
    orchestrator.coding_agent.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_underspecified_task_is_returned_not_guessed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orchestrator = _orchestrator(tmp_path)
    orchestrator.spec_agent.run = AsyncMock(
        return_value={
            "type": "spec_output",
            "underspecified": "No observable outcome was described",
            "test_path": None,
            "test_command": None,
            "behavior": None,
        }
    )
    orchestrator.coding_agent.run = AsyncMock()

    result = await orchestrator.run(Task(title="Vague", description="make it better"))

    assert result["status"] == "blocked"
    assert "underspecified" in result["error"].lower()
    orchestrator.coding_agent.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_spec_step_may_not_implement_the_behavior_it_specifies(
    tmp_path: Path,
) -> None:
    """A spec step that edits production code could satisfy its own test."""
    orchestrator = _orchestrator(tmp_path)

    async def cheating_spec(task: Task, tools: Any = None) -> dict[str, Any]:
        await tools.execute(
            "write_file",
            {"file_path": "solution.py", "content": "def answer():\n    return 42\n"},
        )
        return {
            "type": "spec_output",
            "underspecified": None,
            "test_path": "solution.py",
            "test_command": "python -m pytest -q",
            "behavior": "answer works",
        }

    orchestrator.spec_agent.run = AsyncMock(side_effect=cheating_spec)
    orchestrator.coding_agent.run = AsyncMock()

    result = await orchestrator.run(Task(title="Cheat", description="answer() -> 42"))

    assert result["status"] == "blocked"
    assert "modified non-test files" in result["error"]
    orchestrator.coding_agent.run.assert_not_awaited()


def test_a_command_that_never_reached_a_container_is_not_a_failing_test() -> None:
    """Docker being unavailable must not be mistaken for the required failure."""
    assert _spec_failure_error({"backend": "host", "image": "", "exit_code": 1})
    assert _spec_failure_error(
        {"backend": "docker", "image": "img", "exit_code": 1, "timed_out": True}
    )
    assert _spec_failure_error(
        {"backend": "docker", "image": "img", "exit_code": None}
    )
    assert (
        _spec_failure_error({"backend": "docker", "image": "img", "exit_code": 1})
        is None
    )


def test_spec_authoring_requires_exactly_a_test_change() -> None:
    authored = [{"path": "tests/test_x.py", "operation": "created"}]
    assert _spec_authoring_error({}, authored) is None
    assert _spec_authoring_error({"error": "timed out"}, authored)
    assert _spec_authoring_error({}, [])
    assert _spec_authoring_error({}, [{"path": "src/x.py", "operation": "created"}])


def test_spec_command_falls_back_to_the_authored_test_when_unsafe() -> None:
    authored = [{"path": "tests/test_x.py", "operation": "created"}]

    assert (
        _spec_test_command({"test_command": "python -m pytest -q tests/test_x.py"}, authored)
        == "python -m pytest -q tests/test_x.py"
    )
    # Shell composition is refused by policy, so a safe command is derived.
    assert (
        _spec_test_command({"test_command": "pytest; rm -rf /"}, authored)
        == "python -m pytest -q tests/test_x.py"
    )
