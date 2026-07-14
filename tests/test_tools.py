"""Tests for filesystem and terminal tools."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tools.filesystem import FileSystemTools
from src.tools.terminal import TerminalTools
from src.tools.registry import ToolRegistry


# ── FileSystemTools ───────────────────────────────────────────────────────────

class TestFileSystemTools:
    @pytest.fixture
    def workspace(self, tmp_path: Path) -> FileSystemTools:
        return FileSystemTools(str(tmp_path))

    @pytest.mark.asyncio
    async def test_write_and_read_file(self, workspace: FileSystemTools) -> None:
        write_result = await workspace.write_file("hello.txt", "Hello, World!")
        assert write_result.success is True

        read_result = await workspace.read_file("hello.txt")
        assert read_result.success is True
        assert read_result.output == "Hello, World!"

    @pytest.mark.asyncio
    async def test_write_creates_nested_dirs(self, workspace: FileSystemTools) -> None:
        result = await workspace.write_file("a/b/c/deep.py", "x = 1")
        assert result.success is True

    @pytest.mark.asyncio
    async def test_read_nonexistent_file_fails(self, workspace: FileSystemTools) -> None:
        result = await workspace.read_file("missing.txt")
        assert result.success is False
        assert "not found" in (result.error or "").lower()

    @pytest.mark.asyncio
    async def test_directory_traversal_blocked(self, workspace: FileSystemTools) -> None:
        result = await workspace.read_file("../../etc/passwd")
        assert result.success is False
        assert result.error is not None

    @pytest.mark.asyncio
    async def test_secret_path_and_symlink_alias_blocked(
        self, workspace: FileSystemTools, tmp_path: Path
    ) -> None:
        (tmp_path / ".env").write_text("SECRET=value")
        (tmp_path / "alias.txt").symlink_to(tmp_path / ".env")
        direct = await workspace.read_file(".env")
        alias = await workspace.read_file("alias.txt")
        key = await workspace.write_file("deploy.pem", "private")
        assert direct.success is False
        assert alias.success is False
        assert key.success is False

    @pytest.mark.asyncio
    async def test_list_directory(self, workspace: FileSystemTools, tmp_path: Path) -> None:
        (tmp_path / "a.py").write_text("x = 1")
        (tmp_path / "b.txt").write_text("hello")
        result = await workspace.list_directory(".")
        assert result.success is True
        assert "a.py" in result.output
        assert "b.txt" in result.output

    @pytest.mark.asyncio
    async def test_list_nonexistent_directory(self, workspace: FileSystemTools) -> None:
        result = await workspace.list_directory("no_such_dir")
        assert result.success is False

    @pytest.mark.asyncio
    async def test_search_files_finds_pattern(self, workspace: FileSystemTools, tmp_path: Path) -> None:
        (tmp_path / "main.py").write_text("pass")
        (tmp_path / "utils.py").write_text("pass")
        (tmp_path / "README.md").write_text("docs")
        result = await workspace.search_files("*.py")
        assert result.success is True
        found = result.output
        assert any("main.py" in f for f in found)
        assert any("utils.py" in f for f in found)
        assert not any("README.md" in f for f in found)

    @pytest.mark.asyncio
    async def test_write_returns_byte_count(self, workspace: FileSystemTools) -> None:
        content = "x" * 100
        result = await workspace.write_file("big.txt", content)
        assert result.success is True
        assert "100" in str(result.output)


# ── TerminalTools ─────────────────────────────────────────────────────────────

class TestTerminalTools:
    @pytest.fixture
    def terminal(self, tmp_path: Path) -> TerminalTools:
        return TerminalTools(str(tmp_path))

    @pytest.mark.asyncio
    async def test_echo_command(self, terminal: TerminalTools) -> None:
        result = await terminal.run_command("echo hello")
        assert result.success is True
        assert "hello" in result.output["stdout"]

    @pytest.mark.asyncio
    async def test_python_version(self, terminal: TerminalTools) -> None:
        result = await terminal.run_command("python3 --version")
        # Either success or stderr — just should not be None
        assert result.output is not None

    @pytest.mark.asyncio
    async def test_nonexistent_command_fails(self, terminal: TerminalTools) -> None:
        result = await terminal.run_command("definitely_not_a_real_command_xyz")
        # Either fails to find or returns non-zero exit code
        assert result.success is False or "not found" in str(result.output).lower()

    @pytest.mark.asyncio
    async def test_timeout_enforced(self, terminal: TerminalTools) -> None:
        result = await terminal.run_command("sleep 5", timeout=1)
        assert result.success is False
        assert "timed out" in (result.error or "").lower()

    def test_blocked_rm_rf(self, terminal: TerminalTools) -> None:
        allowed, reason = terminal._validate_command("rm -rf /")
        assert allowed is False
        assert reason is not None

    def test_blocked_sudo(self, terminal: TerminalTools) -> None:
        allowed, reason = terminal._validate_command("sudo rm file")
        assert allowed is False

    def test_blocked_shutdown(self, terminal: TerminalTools) -> None:
        allowed, reason = terminal._validate_command("shutdown -h now")
        assert allowed is False

    def test_safe_command_allowed(self, terminal: TerminalTools) -> None:
        allowed, reason = terminal._validate_command("ls -la")
        assert allowed is True
        assert reason is None

    @pytest.mark.asyncio
    async def test_blocked_command_is_not_logged_verbatim(
        self, terminal: TerminalTools, caplog: pytest.LogCaptureFixture
    ) -> None:
        marker = "SENSITIVE_COMMAND_MARKER"
        result = await terminal.run_command(f"sudo {marker}")
        assert result.success is False
        assert marker not in caplog.text

    @pytest.mark.asyncio
    async def test_command_stderr_captured(self, terminal: TerminalTools) -> None:
        result = await terminal.run_command("ls /path/that/does/not/exist/for/real")
        assert result.output is not None
        assert result.success is False
        assert result.output["backend"] == "docker"


# ── ToolRegistry ──────────────────────────────────────────────────────────────

class TestToolRegistry:
    def test_all_tools_registered(self, tmp_path: Path) -> None:
        registry = ToolRegistry(str(tmp_path))
        names = registry.get_tool_names()
        assert "read_file" in names
        assert "write_file" in names
        assert "list_directory" in names
        assert "search_files" in names
        assert "run_command" in names

    def test_get_schemas_all(self, tmp_path: Path) -> None:
        registry = ToolRegistry(str(tmp_path))
        schemas = registry.get_schemas()
        assert len(schemas) == 5
        for s in schemas:
            assert "name" in s
            assert "description" in s
            assert "parameters" in s

    def test_get_schemas_filtered(self, tmp_path: Path) -> None:
        registry = ToolRegistry(str(tmp_path))
        schemas = registry.get_schemas(["read_file", "write_file"])
        assert len(schemas) == 2
        names = {s["name"] for s in schemas}
        assert names == {"read_file", "write_file"}

    def test_get_schemas_unknown_tool_skipped(self, tmp_path: Path) -> None:
        registry = ToolRegistry(str(tmp_path))
        schemas = registry.get_schemas(["read_file", "nonexistent_tool"])
        assert len(schemas) == 1

    @pytest.mark.asyncio
    async def test_execute_unknown_tool(self, tmp_path: Path) -> None:
        registry = ToolRegistry(str(tmp_path))
        result = await registry.execute("not_a_tool", {})
        assert result.success is False
        assert "not_a_tool" in (result.error or "")
