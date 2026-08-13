"""Declared run budgets are enforced at every graph node boundary."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.core.config import Settings
from src.core.models import Task
from src.core.run_models import RunBudgets, RunStatus, TaskRun
from src.orchestrator.graph import Orchestrator
from src.orchestrator.planner import _default_plan
from src.tools.governance import (
    GovernedToolScope,
    ToolActor,
    ToolProfile,
)


def _orchestrator(root: Path, llm: Any = None, **overrides: Any) -> Orchestrator:
    settings = Settings(
        workspace_dir=root,
        memory_enabled=False,
        max_agent_retries=1,
        **{"spec_enabled": False, "localizer_enabled": False, **overrides},
    )
    return Orchestrator(settings, llm or MagicMock(), MagicMock(), MagicMock())


def _run(**budget_overrides: Any) -> TaskRun:
    return TaskRun(
        repository_id="scratch:test",
        base_revision="unversioned",
        request="Do the thing",
        budgets=RunBudgets(**budget_overrides),
    )


def test_elapsed_wall_clock_beyond_the_deadline_stops_the_run(tmp_path: Path) -> None:
    orchestrator = _orchestrator(tmp_path)
    run = _run(deadline_seconds=60).model_copy(
        update={"created_at": datetime.now(timezone.utc) - timedelta(seconds=61)}
    )

    error = orchestrator._budget_error(run, "task-1")

    assert error is not None
    assert "deadline" in error


def test_a_run_inside_its_deadline_continues(tmp_path: Path) -> None:
    orchestrator = _orchestrator(tmp_path)

    assert orchestrator._budget_error(_run(deadline_seconds=60), "task-1") is None


def test_observed_model_calls_beyond_the_budget_stop_the_run(tmp_path: Path) -> None:
    llm = MagicMock()
    llm.task_metrics_snapshot = MagicMock(return_value={"provider_calls": 9})
    orchestrator = _orchestrator(tmp_path, llm=llm)

    error = orchestrator._budget_error(_run(model_calls=8), "task-1")

    assert error is not None
    assert "model calls" in error
    assert orchestrator._budget_error(_run(model_calls=9), "task-1") is None


def test_a_gateway_without_metrics_never_fabricates_usage(tmp_path: Path) -> None:
    llm = SimpleNamespace()
    orchestrator = _orchestrator(tmp_path, llm=llm)

    assert orchestrator._model_calls("task-1") == 0
    assert orchestrator._budget_error(_run(model_calls=1), "task-1") is None


@pytest.mark.asyncio
async def test_observed_tool_calls_are_counted_across_agent_capabilities(
    tmp_path: Path,
) -> None:
    orchestrator = _orchestrator(tmp_path)
    task = Task(title="Budget", description="Count tool calls")
    backend = MagicMock()
    backend.get_tool_names.return_value = ["read_file", "write_file"]
    backend.execute = AsyncMock()
    scope = GovernedToolScope(
        backend,
        task.task_id,
        ToolProfile.for_actor(ToolActor.SUPERVISOR_READ),
        workspace_root=tmp_path,
    )
    orchestrator._governed_tools[str(task.task_id)] = {ToolActor.SUPERVISOR_READ: scope}

    # A refused call is still an observed attempt, so it still spends budget.
    denied = await scope.execute("write_file", {"file_path": "a.py", "content": "x"})

    assert denied.success is False
    assert orchestrator._tool_calls(str(task.task_id)) == 1
    error = orchestrator._budget_error(_run(tool_calls=0), str(task.task_id))
    assert error is not None
    assert "tool calls" in error


@pytest.mark.asyncio
async def test_exhausted_budget_blocks_the_run_instead_of_failing_it(
    tmp_path: Path,
) -> None:
    """An exhausted budget is a gate that did not pass, not an internal error."""
    llm = MagicMock()
    llm.task_metrics_snapshot = MagicMock(return_value={"provider_calls": 50})
    orchestrator = _orchestrator(tmp_path, llm=llm, run_max_model_calls=1)
    orchestrator.planner.plan = AsyncMock(
        side_effect=lambda task: [
            step.model_dump(mode="json") for step in _default_plan(task)
        ]
    )
    orchestrator.coding_agent.run = AsyncMock()

    result = await orchestrator.run(Task(title="Budget", description="Stop early"))

    assert result["status"] == "blocked"
    assert "model calls" in result["error"]
    assert result["run"]["status"] == RunStatus.BLOCKED.value
    # The budget is checked before the node does any work.
    orchestrator.coding_agent.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_budgets_are_taken_from_settings_rather_than_model_defaults(
    tmp_path: Path,
) -> None:
    orchestrator = _orchestrator(
        tmp_path,
        run_deadline_seconds=123,
        run_max_model_calls=7,
        run_max_tool_calls=11,
    )
    orchestrator.planner.plan = AsyncMock(return_value=[])

    result = await orchestrator.run(Task(title="Budget", description="Read budgets"))

    budgets = result["run"]["budgets"]
    assert budgets["deadline_seconds"] == 123
    assert budgets["model_calls"] == 7
    assert budgets["tool_calls"] == 11
    assert budgets["repair_attempts"] == 1
