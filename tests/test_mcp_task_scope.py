"""Task-rooted MCP capability and structured command result tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.core.config import Settings
from src.mcp.client import MCPClientManager, _subprocess_errlog


def test_mcp_child_stderr_has_real_file_descriptor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class LoggingProxy:
        pass

    monkeypatch.setattr("sys.__stderr__", LoggingProxy())
    stream, owned = _subprocess_errlog()
    try:
        assert owned is True
        assert isinstance(stream.fileno(), int)
    finally:
        stream.close()


@pytest.mark.asyncio
async def test_task_mcp_is_rooted_and_command_failure_propagates(tmp_path: Path) -> None:
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    manager = MCPClientManager(Settings(_env_file=None, workspace_dir=tmp_path))
    scope = await manager.create_filesystem_scope(task_dir)
    try:
        written = await scope.execute("write_file", {"file_path": "inside.txt", "content": "ok"})
        escaped = await scope.execute("write_file", {"file_path": "../outside.txt", "content": "no"})
        failed = await scope.execute("run_command", {"command": "exit 7"})

        assert written.success is True
        assert (task_dir / "inside.txt").read_text() == "ok"
        assert escaped.success is False
        assert not (tmp_path / "outside.txt").exists()
        assert failed.success is False
        assert failed.output["exit_code"] == 7
    finally:
        await scope.close()
