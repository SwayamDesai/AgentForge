"""A repair loop that stops making progress is blocked before it burns budget."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.core.config import Settings
from src.core.models import Task
from src.orchestrator.graph import Orchestrator, _stalled
from src.orchestrator.planner import _default_plan


def _orchestrator(root: Path, retries: int = 3) -> Orchestrator:
    settings = Settings(
        workspace_dir=root,
        memory_enabled=False,
        max_agent_retries=retries,
        spec_enabled=False,
        localizer_enabled=False,
    )
    return Orchestrator(settings, MagicMock(), MagicMock(), MagicMock())


def _failing_test(command: str) -> dict[str, Any]:
    return {
        "command": command,
        "success": False,
        "exit_code": 1,
        "timed_out": False,
        "stdout": "FAILED test_answer",
        "stderr": "assert 1 == 2",
        "error": "Command exited with code 1",
        "passed": 0,
        "failed": 1,
        "errors": 0,
        "backend": "docker",
        "container_id": "container-1",
        "image": "agentforge-executor:py312",
        "image_id": "sha256:test-image",
        "duration_ms": 11,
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


@pytest.mark.asyncio
async def test_oscillating_repair_is_blocked_before_the_retry_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An agent that flips a file back to a previously failing state is stopped.

    Attempt 3 reproduces attempt 1 exactly — same artifact digest, same test
    failure — so a fourth attempt cannot be justified even though the retry
    budget still allows one.
    """
    orchestrator = _orchestrator(tmp_path, retries=3)
    orchestrator.planner.plan = AsyncMock(
        side_effect=lambda task: [
            step.model_dump(mode="json") for step in _default_plan(task)
        ]
    )
    contents = ["VALUE = 1\n", "VALUE = 2\n", "VALUE = 1\n", "VALUE = 3\n"]
    attempts = 0

    async def coding(task: Task, tools: Any = None) -> dict[str, Any]:
        nonlocal attempts
        content = contents[attempts]
        attempts += 1
        await tools.execute(
            "write_file", {"file_path": "solution.py", "content": content}
        )
        return {"summary": "attempt"}

    orchestrator.coding_agent.run = AsyncMock(side_effect=coding)
    orchestrator.review_agent.run = AsyncMock(
        return_value={"approved": True, "comments": [], "summary": "Approved"}
    )
    orchestrator.security_agent.run = AsyncMock(
        return_value={"passed": True, "findings": [], "summary": "Passed"}
    )
    monkeypatch.setattr(
        "src.orchestrator.graph._run_static_checks",
        AsyncMock(side_effect=lambda tools, commands, timeout: _passing_static(commands)),
    )
    monkeypatch.setattr(
        "src.orchestrator.graph._run_tests",
        AsyncMock(side_effect=lambda tools, command: _failing_test(command)),
    )

    result = await orchestrator.run(Task(title="Stuck", description="Return 2"))

    assert result["status"] == "blocked"
    assert "no progress" in result["error"]
    assert result["error"].endswith("identical artifact set")
    # Three coding attempts ran (two repairs), not the four the cap allowed.
    assert attempts == 3
    assert result["retry_counts"] == {"coding": 2}


def test_stalled_needs_both_an_identical_digest_and_failure() -> None:
    same_failure_new_code = [
        {"gate": "test", "attempt": 1, "digest": "d1", "signature": "s1"},
        {"gate": "test", "attempt": 2, "digest": "d2", "signature": "s1"},
    ]
    same_code_new_failure = [
        {"gate": "test", "attempt": 1, "digest": "d1", "signature": "s1"},
        {"gate": "test", "attempt": 2, "digest": "d1", "signature": "s2"},
    ]
    repeated = [
        {"gate": "test", "attempt": 1, "digest": "d1", "signature": "s1"},
        {"gate": "test", "attempt": 2, "digest": "d2", "signature": "s2"},
        {"gate": "test", "attempt": 3, "digest": "d1", "signature": "s1"},
    ]

    assert _stalled([]) is False
    assert _stalled(same_failure_new_code[:1]) is False
    assert _stalled(same_failure_new_code) is False
    assert _stalled(same_code_new_failure) is False
    assert _stalled(repeated) is True


@pytest.mark.asyncio
async def test_progress_history_records_every_failing_hard_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only gates that can trigger repair are recorded, one entry per attempt."""
    orchestrator = _orchestrator(tmp_path, retries=1)
    orchestrator.planner.plan = AsyncMock(
        side_effect=lambda task: [
            step.model_dump(mode="json") for step in _default_plan(task)
        ]
    )
    attempts = 0

    async def coding(task: Task, tools: Any = None) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        await tools.execute(
            "write_file",
            {"file_path": "solution.py", "content": f"VALUE = {attempts}\n"},
        )
        return {"summary": "attempt"}

    orchestrator.coding_agent.run = AsyncMock(side_effect=coding)
    orchestrator.review_agent.run = AsyncMock(
        return_value={"approved": True, "comments": [], "summary": "Approved"}
    )
    orchestrator.security_agent.run = AsyncMock(
        return_value={"passed": True, "findings": [], "summary": "Passed"}
    )
    monkeypatch.setattr(
        "src.orchestrator.graph._run_static_checks",
        AsyncMock(side_effect=lambda tools, commands, timeout: _passing_static(commands)),
    )
    monkeypatch.setattr(
        "src.orchestrator.graph._run_tests",
        AsyncMock(side_effect=lambda tools, command: _failing_test(command)),
    )

    result = await orchestrator.run(Task(title="History", description="Return 2"))

    assert result["status"] == "blocked"
    history = result["progress_history"]
    assert [item["gate"] for item in history] == ["test", "test"]
    assert [item["attempt"] for item in history] == [1, 2]
    # Different code each attempt, so digests differ: a real retry, not a stall.
    assert history[0]["digest"] != history[1]["digest"]
    assert "no progress" not in (result["error"] or "")


@pytest.mark.asyncio
async def test_review_findings_never_trigger_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Advisory review cannot spend a repair attempt or block a verified change."""
    orchestrator = _orchestrator(tmp_path, retries=2)
    orchestrator.planner.plan = AsyncMock(
        side_effect=lambda task: [
            step.model_dump(mode="json") for step in _default_plan(task)
        ]
    )
    coding_calls = 0

    async def coding(task: Task, tools: Any = None) -> dict[str, Any]:
        nonlocal coding_calls
        coding_calls += 1
        await tools.execute(
            "write_file", {"file_path": "solution.py", "content": "VALUE = 1\n"}
        )
        return {"summary": "attempt"}

    orchestrator.coding_agent.run = AsyncMock(side_effect=coding)
    orchestrator.review_agent.run = AsyncMock(
        return_value={
            "approved": False,
            "comments": [{"severity": "BLOCKER", "comment": "I dislike this name"}],
            "summary": "Rejected",
        }
    )
    orchestrator.security_agent.run = AsyncMock(
        return_value={"passed": True, "findings": [], "summary": "Passed"}
    )
    monkeypatch.setattr(
        "src.orchestrator.graph._run_static_checks",
        AsyncMock(side_effect=lambda tools, commands, timeout: _passing_static(commands)),
    )
    monkeypatch.setattr(
        "src.orchestrator.graph._run_tests",
        AsyncMock(
            side_effect=lambda tools, command: {
                **_failing_test(command),
                "success": True,
                "exit_code": 0,
                "failed": 0,
                "passed": 1,
                "error": None,
            }
        ),
    )

    result = await orchestrator.run(Task(title="Advisory", description="Return 1"))

    assert result["status"] == "completed"
    assert coding_calls == 1
    assert result["retry_counts"] == {}
    assert result["progress_history"] == []
    decision = result["final_output"]["terminal_decision"]
    risks = [item["description"] for item in decision["unresolved_risks"]]
    assert any("I dislike this name" in item for item in risks)
    assert all(item["blocking"] is False for item in decision["unresolved_risks"])
    criteria = {
        item["verification_method"]: item
        for item in result["final_output"]["acceptance_criteria"]
    }
    review_criterion = next(
        item
        for item in result["final_output"]["acceptance_criteria"]
        if "reviewed and findings recorded" in item["description"]
    )
    assert review_criterion["required"] is False
    assert review_criterion["status"] == "failed"
    assert criteria["test"]["status"] == "verified"


@pytest.mark.asyncio
async def test_blocking_security_finding_still_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Security is the one model judgement that stays fail-closed."""
    orchestrator = _orchestrator(tmp_path, retries=0)
    orchestrator.planner.plan = AsyncMock(
        side_effect=lambda task: [
            step.model_dump(mode="json") for step in _default_plan(task)
        ]
    )

    async def coding(task: Task, tools: Any = None) -> dict[str, Any]:
        await tools.execute(
            "write_file", {"file_path": "solution.py", "content": "VALUE = 1\n"}
        )
        return {"summary": "attempt"}

    orchestrator.coding_agent.run = AsyncMock(side_effect=coding)
    orchestrator.review_agent.run = AsyncMock(
        return_value={"approved": True, "comments": [], "summary": "Approved"}
    )
    orchestrator.security_agent.run = AsyncMock(
        return_value={
            "passed": False,
            "findings": [
                {"severity": "BLOCKER", "description": "Command injection in exec path"}
            ],
            "summary": "Rejected",
        }
    )
    run_tests = AsyncMock()
    monkeypatch.setattr(
        "src.orchestrator.graph._run_static_checks",
        AsyncMock(side_effect=lambda tools, commands, timeout: _passing_static(commands)),
    )
    monkeypatch.setattr("src.orchestrator.graph._run_tests", run_tests)

    result = await orchestrator.run(Task(title="Unsafe", description="Add exec"))

    assert result["status"] == "blocked"
    assert "Command injection" in result["error"]
    # Verification never ran: the run stopped at the security gate.
    run_tests.assert_not_awaited()
