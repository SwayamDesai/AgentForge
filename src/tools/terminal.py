"""Terminal tools for executing shell commands in a sandboxed workspace."""

from __future__ import annotations

import asyncio
import shlex
from pathlib import Path
from typing import Any

import structlog

from src.core.models import ToolResult

logger = structlog.get_logger(__name__)

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "run_command",
        "description": (
            "Execute a shell command in the workspace directory. "
            "Use for running tests, installing packages, checking syntax."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to execute",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconds",
                    "default": 30,
                },
            },
            "required": ["command"],
        },
    },
]

# Patterns that should never be executed.  Checked as substrings of the
# raw command string (case-insensitive for some, literal for others).
BLOCKED_PATTERNS: list[str] = [
    "rm -rf /",
    "rm -rf /*",
    "mkfs",
    "dd if=",
    "> /dev/",
    ":(){ :|:& };:",  # fork bomb
    "chmod -R 777 /",
    "shutdown",
    "reboot",
    "init 0",
    "init 6",
]

# Commands that require elevated privileges and should be rejected outright.
BLOCKED_PREFIXES: list[str] = [
    "sudo ",
    "su ",
    "doas ",
]

MAX_OUTPUT_CHARS = 50_000  # Truncate extremely large outputs


class TerminalTools:
    """Sandboxed shell command execution for agent tool calls."""

    def __init__(self, workspace_dir: str) -> None:
        self.workspace_dir = str(Path(workspace_dir).resolve())

    # ------------------------------------------------------------------
    # Security
    # ------------------------------------------------------------------

    def _validate_command(self, command: str) -> tuple[bool, str | None]:
        """Check *command* against the blocklist.

        Returns ``(True, None)`` when the command is allowed, or
        ``(False, reason)`` when it should be rejected.
        """
        lower = command.strip().lower()

        for prefix in BLOCKED_PREFIXES:
            if lower.startswith(prefix):
                return False, f"Blocked command prefix: {prefix.strip()}"

        for pattern in BLOCKED_PATTERNS:
            if pattern in command:
                return False, f"Blocked dangerous pattern: {pattern}"

        return True, None

    # ------------------------------------------------------------------
    # Router
    # ------------------------------------------------------------------

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        """Route a tool call to the appropriate handler."""
        if tool_name != "run_command":
            return ToolResult(
                tool_name=tool_name,
                success=False,
                output=None,
                error=f"Unknown terminal tool: {tool_name}",
            )

        try:
            return await self.run_command(**arguments)
        except Exception as exc:
            logger.error("terminal_tool_error", tool=tool_name, error=str(exc))
            return ToolResult(
                tool_name=tool_name,
                success=False,
                output=None,
                error=str(exc),
            )

    # ------------------------------------------------------------------
    # Tool implementation
    # ------------------------------------------------------------------

    async def run_command(self, command: str, timeout: int = 30) -> ToolResult:
        """Run a shell command inside the workspace directory.

        Captures both stdout and stderr.  Enforces a timeout and truncates
        excessively large output.
        """
        allowed, reason = self._validate_command(command)
        if not allowed:
            logger.warning("command_blocked", command=command, reason=reason)
            return ToolResult(
                tool_name="run_command",
                success=False,
                output=None,
                error=f"Command blocked: {reason}",
            )

        # Clamp timeout to a reasonable range
        timeout = max(1, min(timeout, 300))

        logger.info("run_command", command=command, timeout=timeout)

        try:
            process = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self.workspace_dir,
            )

            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    process.communicate(),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
                return ToolResult(
                    tool_name="run_command",
                    success=False,
                    output=None,
                    error=f"Command timed out after {timeout}s",
                )

            stdout = stdout_bytes.decode("utf-8", errors="replace")
            stderr = stderr_bytes.decode("utf-8", errors="replace")

            # Truncate massive outputs
            if len(stdout) > MAX_OUTPUT_CHARS:
                stdout = stdout[:MAX_OUTPUT_CHARS] + "\n... [output truncated]"
            if len(stderr) > MAX_OUTPUT_CHARS:
                stderr = stderr[:MAX_OUTPUT_CHARS] + "\n... [output truncated]"

            combined = ""
            if stdout:
                combined += stdout
            if stderr:
                if combined:
                    combined += "\n"
                combined += f"[stderr]\n{stderr}"

            exit_code = process.returncode
            success = exit_code == 0

            logger.info(
                "command_complete",
                command=command,
                exit_code=exit_code,
                stdout_len=len(stdout),
                stderr_len=len(stderr),
            )

            return ToolResult(
                tool_name="run_command",
                success=success,
                output=combined if combined else "(no output)",
                error=f"Exit code: {exit_code}" if not success else None,
            )

        except FileNotFoundError:
            return ToolResult(
                tool_name="run_command",
                success=False,
                output=None,
                error=f"Shell not found or command not executable: {shlex.split(command)[0] if command else command}",
            )
        except OSError as exc:
            return ToolResult(
                tool_name="run_command",
                success=False,
                output=None,
                error=f"OS error running command: {exc}",
            )
