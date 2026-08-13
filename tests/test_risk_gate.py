"""Blast radius decides how much process a change pays for."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.approvals.service import ApprovalService, InMemoryApprovalStore
from src.core.config import Settings
from src.core.models import Task
from src.orchestrator.graph import (
    Orchestrator,
    _risk_reasons,
    _risk_tier,
)
from src.orchestrator.planner import _default_plan


def _settings(root: Path, **overrides: Any) -> Settings:
    return Settings(
        workspace_dir=root,
        memory_enabled=False,
        max_agent_retries=0,
        spec_enabled=False,
        localizer_enabled=False,
        **overrides,
    )


def _orchestrator(
    root: Path, approvals: ApprovalService | None = None, **overrides: Any
) -> Orchestrator:
    orchestrator = Orchestrator(
        _settings(root, **overrides),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        approval_service=approvals,
    )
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


def _container_result(command: str) -> dict[str, Any]:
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
        "duration_ms": 6,
    }


def _stub_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "src.orchestrator.graph._run_tests",
        AsyncMock(side_effect=lambda tools, command, *a, **k: _container_result(command)),
    )
    monkeypatch.setattr(
        "src.orchestrator.graph._run_static_checks",
        AsyncMock(
            side_effect=lambda tools, commands, timeout: {
                "commands": commands,
                "results": [],
                "success": True,
                "exit_code": 0,
                "stdout": "",
                "stderr": "",
                "timed_out": False,
                "error": None,
                "backend": "docker",
                "duration_ms": 2,
                "failed_command": None,
            }
        ),
    )


def _writer(paths: dict[str, str]) -> Any:
    async def coding(task: Task, tools: Any = None) -> dict[str, Any]:
        for path, content in paths.items():
            await tools.execute("write_file", {"file_path": path, "content": content})
        return {"summary": "done"}

    return coding


# ── Classification ────────────────────────────────────────────────────────────


def test_a_small_ordinary_change_is_trivial(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    changes = [{"path": "src/util.py", "operation": "modified"}]

    assert _risk_tier(changes, settings) == "trivial"
    assert _risk_reasons(changes, settings) == []


def test_a_larger_change_is_normal(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    changes = [
        {"path": f"src/module_{index}.py", "operation": "modified"}
        for index in range(5)
    ]

    assert _risk_tier(changes, settings) == "normal"


@pytest.mark.parametrize(
    "path",
    [
        "src/auth/session.py",
        "src/core/crypto_helpers.py",
        "migrations/0004_add_column.py",
        ".github/workflows/ci.yml",
        "Dockerfile",
        "pyproject.toml",
    ],
)
def test_a_sensitive_path_is_risky(tmp_path: Path, path: str) -> None:
    settings = _settings(tmp_path)
    changes = [{"path": path, "operation": "modified"}]

    assert _risk_tier(changes, settings) == "risky"
    assert _risk_reasons(changes, settings)


def test_a_deletion_is_risky_whatever_the_path(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    changes = [{"path": "src/util.py", "operation": "deleted"}]

    assert _risk_tier(changes, settings) == "risky"
    assert "was deleted" in _risk_reasons(changes, settings)[0]


def test_a_sprawling_change_is_risky(tmp_path: Path) -> None:
    settings = _settings(tmp_path, risk_review_max_files=3)
    changes = [
        {"path": f"src/module_{index}.py", "operation": "modified"}
        for index in range(4)
    ]

    assert _risk_tier(changes, settings) == "risky"
    assert "above the reviewed maximum" in _risk_reasons(changes, settings)[-1]


def test_tiering_can_be_switched_off_entirely(tmp_path: Path) -> None:
    settings = _settings(tmp_path, risk_tiering_enabled=False)
    changes = [{"path": "src/auth.py", "operation": "deleted"}]

    assert _risk_tier(changes, settings) == "normal"


# ── Routing ───────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_review_is_not_skipped_unless_that_is_opted_into(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skipping review removes a signal, so the default keeps it."""
    orchestrator = _orchestrator(tmp_path)
    orchestrator.coding_agent.run = AsyncMock(side_effect=_writer({"a.py": "A = 1\n"}))
    _stub_gates(monkeypatch)

    result = await orchestrator.run(Task(title="Small", description="add a"))

    assert result["status"] == "completed"
    assert result["final_output"]["risk_tier"] == "trivial"
    orchestrator.review_agent.run.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_trivial_change_can_skip_review_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orchestrator = _orchestrator(tmp_path, risk_skip_review_enabled=True)
    orchestrator.coding_agent.run = AsyncMock(side_effect=_writer({"a.py": "A = 1\n"}))
    _stub_gates(monkeypatch)

    result = await orchestrator.run(Task(title="Small", description="add a"))

    assert result["status"] == "completed"
    orchestrator.review_agent.run.assert_not_awaited()
    orchestrator.security_agent.run.assert_not_awaited()
    output = result["final_output"]
    review_criterion = next(
        item
        for item in output["acceptance_criteria"]
        if "reviewed and findings recorded" in item["description"]
    )
    # Reported as not-run rather than as an approval it never received.
    assert review_criterion["status"] == "unknown"
    assert review_criterion["required"] is False
    evidence = next(item for item in output["evidence"] if item["kind"] == "review")
    assert "classified trivial" in evidence["summary"]


# ── The human gate ────────────────────────────────────────────────────────────


def _approvals() -> ApprovalService:
    return ApprovalService(
        InMemoryApprovalStore(), "k" * 64, ttl_seconds=30, wait_seconds=5,
        poll_seconds=0.01,
    )


@pytest.mark.asyncio
async def test_a_risky_change_waits_for_a_person_and_then_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    approvals = _approvals()
    orchestrator = _orchestrator(tmp_path, approvals=approvals)
    task = Task(title="Auth", description="tighten sessions")
    orchestrator.coding_agent.run = AsyncMock(
        side_effect=_writer({"src/auth.py": "SESSION = 1\n"})
    )
    _stub_gates(monkeypatch)

    async def approve_when_asked() -> None:
        for _ in range(500):
            pending = await approvals.list_task(task.task_id)
            if pending:
                await approvals.decide(
                    task.task_id, pending[0].request_id, True, "operator-1"
                )
                return
            await asyncio.sleep(0.01)

    approver = asyncio.create_task(approve_when_asked())
    result = await orchestrator.run(task)
    await approver

    assert result["status"] == "completed"
    gate = result["final_output"]["human_gate"]
    assert gate["required"] is True
    assert gate["risk_tier"] == "risky"
    assert gate["decision"] == "consumed"
    assert gate["decided_by"] == "operator-1"
    assert any("sensitive marker" in reason for reason in gate["reasons"])


@pytest.mark.asyncio
async def test_a_rejected_risky_change_is_blocked_with_evidence_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    approvals = _approvals()
    orchestrator = _orchestrator(tmp_path, approvals=approvals)
    task = Task(title="Auth", description="tighten sessions")
    orchestrator.coding_agent.run = AsyncMock(
        side_effect=_writer({"src/auth.py": "SESSION = 1\n"})
    )
    _stub_gates(monkeypatch)

    async def reject_when_asked() -> None:
        for _ in range(500):
            pending = await approvals.list_task(task.task_id)
            if pending:
                await approvals.decide(
                    task.task_id, pending[0].request_id, False, "operator-2"
                )
                return
            await asyncio.sleep(0.01)

    rejecter = asyncio.create_task(reject_when_asked())
    result = await orchestrator.run(task)
    await rejecter

    assert result["status"] == "blocked"
    assert "rejected" in result["error"]
    # The tests still passed; the change was refused, not broken.
    assert result["agent_results"]["testing"]["success"] is True


@pytest.mark.asyncio
async def test_a_risky_change_fails_closed_without_an_approval_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orchestrator = _orchestrator(tmp_path, approvals=None)
    orchestrator.coding_agent.run = AsyncMock(
        side_effect=_writer({"src/auth.py": "SESSION = 1\n"})
    )
    _stub_gates(monkeypatch)

    result = await orchestrator.run(Task(title="Auth", description="tighten sessions"))

    assert result["status"] == "blocked"
    assert "approval service is unavailable" in result["error"]


@pytest.mark.asyncio
async def test_an_ordinary_change_never_asks_for_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    approvals = _approvals()
    orchestrator = _orchestrator(tmp_path, approvals=approvals)
    task = Task(title="Plain", description="add a value")
    orchestrator.coding_agent.run = AsyncMock(side_effect=_writer({"a.py": "A = 1\n"}))
    _stub_gates(monkeypatch)

    result = await orchestrator.run(task)

    assert result["status"] == "completed"
    assert result["final_output"]["human_gate"] == {
        "required": False,
        "risk_tier": "trivial",
    }
    assert await approvals.list_task(task.task_id) == []


@pytest.mark.asyncio
async def test_the_human_gate_can_be_switched_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orchestrator = _orchestrator(tmp_path, approvals=_approvals(), human_gate_enabled=False)
    orchestrator.coding_agent.run = AsyncMock(
        side_effect=_writer({"src/auth.py": "SESSION = 1\n"})
    )
    _stub_gates(monkeypatch)

    result = await orchestrator.run(Task(title="Auth", description="tighten sessions"))

    assert result["status"] == "completed"
    assert result["final_output"]["human_gate"]["required"] is False
    assert result["final_output"]["risk_tier"] == "risky"


# ── Marker anchoring ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "path",
    [
        "docs/AUTHORS.md",
        "tests/test_tokenizer.py",
        "src/ui/AuthorBadge.tsx",
        "src/authors/list.py",
    ],
)
def test_a_word_that_merely_contains_a_marker_is_not_risky(
    tmp_path: Path, path: str
) -> None:
    """Substring matching would send ordinary files to a human gate."""
    settings = _settings(tmp_path)

    assert _risk_reasons([{"path": path, "operation": "modified"}], settings) == []
    assert _risk_tier([{"path": path, "operation": "modified"}], settings) == "trivial"


@pytest.mark.parametrize(
    "path",
    [
        "src/login/session.py",
        "src/creds/keystore.py",
        "src/credentials.py",
        ".env.production",
        "config/.env",
        "Jenkinsfile",
        ".gitlab-ci.yml",
        "uv.lock",
        "src/jwt_helper.py",
        "app/rbac/policy.py",
        ".github/workflows/release.yml",
    ],
)
def test_consequential_paths_are_risky_even_without_the_obvious_word(
    tmp_path: Path, path: str
) -> None:
    """A false negative here defeats the gate, so these must all be caught."""
    settings = _settings(tmp_path)
    changes = [{"path": path, "operation": "modified"}]

    assert _risk_tier(changes, settings) == "risky", path
    assert _risk_reasons(changes, settings)


@pytest.mark.asyncio
async def test_the_approver_can_read_why_a_change_is_risky(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stored request is what the operator sees, so it must carry the reason."""
    approvals = _approvals()
    orchestrator = _orchestrator(tmp_path, approvals=approvals)
    task = Task(title="Auth", description="tighten sessions")
    orchestrator.coding_agent.run = AsyncMock(
        side_effect=_writer({"src/auth/session.py": "SESSION = 1\n"})
    )
    _stub_gates(monkeypatch)
    captured: dict[str, Any] = {}

    async def reject_when_asked() -> None:
        for _ in range(500):
            pending = await approvals.list_task(task.task_id)
            if pending:
                captured["summary"] = pending[0].argument_summary
                await approvals.decide(
                    task.task_id, pending[0].request_id, False, "operator"
                )
                return
            await asyncio.sleep(0.01)

    rejecter = asyncio.create_task(reject_when_asked())
    await orchestrator.run(task)
    await rejecter

    summary = captured["summary"]
    assert "sensitive marker" in summary["reasons"]
    assert summary["changed_file_count"] == 1
    assert summary["risk_tier"] == "risky"


@pytest.mark.asyncio
async def test_an_exhausted_budget_stops_the_gate_before_it_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate is a node like any other: it must respect the run's budgets."""
    llm = MagicMock()
    llm.task_metrics_snapshot = MagicMock(return_value={"provider_calls": 0})
    approvals = _approvals()
    orchestrator = Orchestrator(
        _settings(tmp_path, run_max_tool_calls=1),
        llm,
        MagicMock(),
        MagicMock(),
        approval_service=approvals,
    )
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
    orchestrator.coding_agent.run = AsyncMock(
        side_effect=_writer({"src/auth/session.py": "SESSION = 1\n"})
    )
    _stub_gates(monkeypatch)
    task = Task(title="Auth", description="tighten sessions")

    result = await orchestrator.run(task)

    assert result["status"] == "blocked"
    assert "tool calls" in result["error"]
    # No approval was requested: the run stopped before the gate could wait.
    assert await approvals.list_task(task.task_id) == []
