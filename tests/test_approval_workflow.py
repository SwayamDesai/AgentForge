from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from unittest.mock import AsyncMock, patch

from src.approvals.models import ApprovalStatus
from src.approvals.service import ApprovalService, InMemoryApprovalStore, resolve_approval_signing_key
from src.core.models import ToolResult
from src.tools.governance import GovernedToolScope, ToolActor, ToolProfile
from src.agents.coding import CodingAgent


class Backend:
    def __init__(self) -> None:
        self.calls = 0

    def get_tool_names(self) -> list[str]:
        return ["delete_file", "move_file", "navigate", "create_or_update_file"]

    async def execute(self, name: str, arguments: dict) -> ToolResult:
        self.calls += 1
        return ToolResult(tool_name=name, success=True, output="done")


def service(*, ttl: int = 30, wait: int = 2) -> ApprovalService:
    return ApprovalService(
        InMemoryApprovalStore(), "a" * 32,
        ttl_seconds=ttl, wait_seconds=wait, poll_seconds=0.01,
    )


def test_coding_agent_declares_only_narrow_approval_tools() -> None:
    agent = object.__new__(CodingAgent)
    assert {"delete_file", "move_file", "create_or_update_file", "navigate"} <= set(
        agent.available_tools
    )
    assert "push_workspace_files" not in agent.available_tools
    assert "evaluate_js" not in agent.available_tools


def test_generated_signing_key_is_private_app_state(tmp_path: Path) -> None:
    key_path = tmp_path / "app-state" / "approval-signing.key"
    key = resolve_approval_signing_key("", key_path)
    assert len(key) == 64
    assert key_path.read_text() == key
    assert key_path.stat().st_mode & 0o077 == 0


@pytest.mark.asyncio
async def test_backend_runs_once_only_after_exact_approval(tmp_path: Path) -> None:
    approvals = service()
    backend = Backend()
    task_id = uuid4()
    scope = GovernedToolScope(
        backend, task_id, ToolProfile.for_actor(ToolActor.IMPLEMENTER),
        workspace_root=tmp_path, approval_service=approvals,
    )

    pending_call = asyncio.create_task(scope.execute("delete_file", {"file_path": "old.py"}))
    while not (requests := await approvals.list_task(task_id)):
        await asyncio.sleep(0.01)
    assert backend.calls == 0
    assert requests[0].argument_summary == {"file_path": "old.py"}
    assert await approvals.decide(task_id, requests[0].request_id, True, "reviewer")

    result = await pending_call
    assert result.success is True
    assert backend.calls == 1
    stored = (await approvals.list_task(task_id))[0]
    assert stored.status == ApprovalStatus.CONSUMED
    assert stored.decided_by == "reviewer"
    governance = result.metadata["governance"]
    assert governance["approval_request_id"] == str(stored.request_id)
    assert governance["approval_decided_by"] == "reviewer"


@pytest.mark.asyncio
async def test_reject_wrong_task_and_replay_fail_closed(tmp_path: Path) -> None:
    approvals = service()
    backend = Backend()
    task_id = uuid4()
    scope = GovernedToolScope(
        backend, task_id, ToolProfile.for_actor(ToolActor.IMPLEMENTER),
        workspace_root=tmp_path, approval_service=approvals,
    )
    call = asyncio.create_task(scope.execute("move_file", {"source": "a.py", "destination": "b.py"}))
    while not (requests := await approvals.list_task(task_id)):
        await asyncio.sleep(0.01)
    request = requests[0]
    assert not await approvals.decide(uuid4(), request.request_id, True)
    assert await approvals.decide(task_id, request.request_id, False)
    result = await call
    assert not result.success
    assert backend.calls == 0
    assert not await approvals.decide(task_id, request.request_id, True)


@pytest.mark.asyncio
async def test_policy_denial_happens_before_approval_request(tmp_path: Path) -> None:
    approvals = service()
    backend = Backend()
    task_id = uuid4()
    scope = GovernedToolScope(
        backend, task_id, ToolProfile.for_actor(ToolActor.IMPLEMENTER),
        workspace_root=tmp_path, approval_service=approvals,
    )
    result = await scope.execute("delete_file", {"file_path": "../outside"})
    assert result.metadata["governance"]["error_code"] == "policy_denied"
    assert await approvals.list_task(task_id) == []
    assert backend.calls == 0


@pytest.mark.asyncio
async def test_secret_in_any_approval_argument_is_suppressed(tmp_path: Path) -> None:
    approvals = service()
    backend = Backend()
    task_id = uuid4()
    scope = GovernedToolScope(
        backend, task_id, ToolProfile.for_actor(ToolActor.IMPLEMENTER),
        workspace_root=tmp_path, approval_service=approvals,
    )
    result = await scope.execute(
        "navigate", {"url": "https://example.com/?token=gsk_abcdefghijklmnopqrstuvwxyz"}
    )
    assert result.metadata["governance"]["error_code"] == "secret_detected"
    assert await approvals.list_task(task_id) == []


@pytest.mark.asyncio
async def test_running_tool_can_be_approved_through_api(tmp_path: Path) -> None:
    import src.api.main as main_module

    approvals = service()
    backend = Backend()
    task_id = uuid4()
    task = type("StoredTask", (), {"task_id": task_id})()
    db = type("DB", (), {})()
    db.get_task = AsyncMock(return_value=task)
    scope = GovernedToolScope(
        backend, task_id, ToolProfile.for_actor(ToolActor.IMPLEMENTER),
        workspace_root=tmp_path, approval_service=approvals,
    )
    running = asyncio.create_task(scope.execute("delete_file", {"file_path": "old.py"}))
    while not (requests := await approvals.list_task(task_id)):
        await asyncio.sleep(0.01)

    state = {**main_module._state, "db": db, "approvals": approvals}
    with patch.object(main_module, "_state", state):
        async with AsyncClient(
            transport=ASGITransport(app=main_module.app), base_url="http://test"
        ) as client:
            response = await client.post(
                f"/tasks/{task_id}/approvals/{requests[0].request_id}/approve",
                json={"approve": True, "decided_by": "api-reviewer"},
            )
    assert response.status_code == 200
    result = await running
    assert result.success
    assert backend.calls == 1
    assert result.metadata["governance"]["approval_decided_by"] == "api-reviewer"


@pytest.mark.asyncio
async def test_missing_signing_key_denies_without_backend(tmp_path: Path) -> None:
    approvals = ApprovalService(InMemoryApprovalStore(), "", wait_seconds=1)
    backend = Backend()
    scope = GovernedToolScope(
        backend, uuid4(), ToolProfile.for_actor(ToolActor.IMPLEMENTER),
        workspace_root=tmp_path, approval_service=approvals,
    )
    result = await scope.execute("navigate", {"url": "https://example.com"})
    assert not result.success
    assert result.metadata["governance"]["error_code"] == "approval_required"
    assert backend.calls == 0


@pytest.mark.asyncio
async def test_concurrent_consumption_is_one_use() -> None:
    approvals = service()
    task_id = uuid4()
    request = await approvals.request(task_id, "implementer", "delete_file", {"file_path": "a.py"})
    assert await approvals.decide(task_id, request.request_id, True)
    outcomes = await asyncio.gather(
        approvals.await_decision(request), approvals.await_decision(request)
    )
    assert outcomes.count(ApprovalStatus.CONSUMED) == 1
    assert outcomes.count(ApprovalStatus.REJECTED) + outcomes.count(ApprovalStatus.CONSUMED) + outcomes.count(ApprovalStatus.EXPIRED) == 2
