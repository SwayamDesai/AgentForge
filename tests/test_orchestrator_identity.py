"""Identity invariants for context enrichment and repair attempts."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.core.config import Settings
from src.core.models import Task, ToolResult
from src.memory.models import MemoryContext, MemoryScope
from src.orchestrator.graph import Orchestrator
from src.orchestrator.planner import _default_plan


class _NoopGraph:
    def __init__(self) -> None:
        self.initial_state: dict[str, Any] | None = None

    async def astream(self, initial_state: dict[str, Any], **_: Any):
        self.initial_state = initial_state
        yield {
            "finalize": {
                "status": "completed",
                "final_output": {"status": "completed"},
            }
        }


def _tools() -> MagicMock:
    tools = MagicMock()
    tools.get_tool_names.return_value = []
    tools.get_schemas.return_value = []
    tools.execute = AsyncMock(
        return_value=ToolResult(
            tool_name="run_command",
            success=True,
            output="1 passed",
            error=None,
        )
    )
    return tools


def _orchestrator(tmp_path: Path, memory: Any = None) -> Orchestrator:
    settings = Settings(
        workspace_dir=tmp_path,
        memory_enabled=memory is not None,
        max_agent_retries=1,
        spec_enabled=False,
        localizer_enabled=False,
    )
    llm = MagicMock()
    rag = MagicMock()
    return Orchestrator(settings, llm, _tools(), rag, memory_service=memory)


@pytest.mark.asyncio
async def test_scoped_memory_context_preserves_task_identity(tmp_path: Path) -> None:
    memory = MagicMock()
    memory.recall = AsyncMock(
        side_effect=lambda scope, query: MemoryContext(
            scope=scope,
            rendered="A verified prior lesson",
            characters=23,
        )
    )
    memory.checkpoint = AsyncMock()
    memory.commit_verified_run = AsyncMock(return_value=False)
    memory.finish = AsyncMock()

    orchestrator = _orchestrator(tmp_path, memory)
    graph = _NoopGraph()
    orchestrator._graph = graph
    task = Task(title="Stable identity", description="Make a change")

    await orchestrator.run(task)

    assert graph.initial_state is not None
    assert graph.initial_state["task_data"]["task_id"] == str(task.task_id)
    assert graph.initial_state["task_data"]["metadata"]["memory_context"]
    recalled_scope = memory.recall.await_args.args[0]
    assert recalled_scope == MemoryScope(
        repository_id=f"scratch:{task.task_id}",
        revision="unversioned",
        task_id=task.task_id,
    )


@pytest.mark.asyncio
async def test_memory_outage_does_not_change_orchestration_result(tmp_path: Path) -> None:
    memory = MagicMock()
    memory.recall = AsyncMock(side_effect=RuntimeError("vector store unavailable"))
    memory.checkpoint = AsyncMock(side_effect=RuntimeError("redis unavailable"))
    memory.commit_verified_run = AsyncMock(side_effect=RuntimeError("write unavailable"))
    memory.finish = AsyncMock(side_effect=RuntimeError("cleanup unavailable"))
    orchestrator = _orchestrator(tmp_path, memory)
    orchestrator._graph = _NoopGraph()

    result = await orchestrator.run(Task(title="Resilient", description="Make a change"))

    assert result["status"] == "completed"
    memory.recall.assert_awaited_once()
    memory.commit_verified_run.assert_awaited_once()


@pytest.mark.asyncio
async def test_repair_attempt_preserves_task_and_workspace_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orchestrator = _orchestrator(tmp_path)
    task = Task(title="Repair", description="Implement behavior")

    orchestrator.planner.plan = AsyncMock(
        side_effect=lambda planned_task: [
            step.model_dump(mode="json") for step in _default_plan(planned_task)
        ]
    )
    coding_attempt = 0

    async def write_attempt(task: Task, tools: Any = None) -> dict[str, Any]:
        nonlocal coding_attempt
        coding_attempt += 1
        assert tools is not None
        await tools.execute(
            "write_file",
            {"file_path": "solution.py", "content": f"VALUE = {coding_attempt}\n"},
        )
        return {"raw_output": "", "files_created": [{"path": "solution.py"}]}

    orchestrator.coding_agent.run = AsyncMock(side_effect=write_attempt)
    orchestrator.review_agent.run = AsyncMock(
        return_value={"approved": True, "comments": [], "summary": "Approved"}
    )
    orchestrator.security_agent.run = AsyncMock(
        return_value={"passed": True, "findings": [], "summary": "No findings"}
    )

    async def static_checks(
        tools: Any, commands: list[str], timeout: int
    ) -> dict[str, Any]:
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
            "duration_ms": 4,
            "failed_command": None,
        }

    monkeypatch.setattr("src.orchestrator.graph._run_static_checks", static_checks)

    def _observation(*, success: bool) -> dict[str, Any]:
        return {
            "command": "pytest -q",
            "success": success,
            "exit_code": 0 if success else 1,
            "timed_out": False,
            "stdout": "1 passed" if success else "FAILED test_value",
            "stderr": "" if success else "assert 1 == 2",
            "error": None if success else "Command exited with code 1",
            "passed": 1 if success else 0,
            "failed": 0 if success else 1,
            "errors": 0,
            "backend": "docker",
            "container_id": "test-container",
            "image": "agentforge-executor:py312",
            "image_id": "sha256:test-image",
            "duration_ms": 10,
        }

    # Verification is the hard gate, so it is what drives the repair attempt.
    observations = [_observation(success=False), _observation(success=True)]
    monkeypatch.setattr(
        "src.orchestrator.graph._run_tests",
        AsyncMock(side_effect=lambda tools, command: observations.pop(0)),
    )

    result = await orchestrator.run(task)

    coding_task_ids = [call.args[0].task_id for call in orchestrator.coding_agent.run.await_args_list]
    assert coding_task_ids == [task.task_id, task.task_id]
    assert result["retry_counts"] == {"coding": 1}
    assert (tmp_path / str(task.task_id)).is_dir()
    assert len([path for path in tmp_path.iterdir() if path.is_dir()]) == 1
