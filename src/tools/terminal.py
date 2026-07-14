"""Terminal tools for executing shell commands in a sandboxed workspace."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any

import structlog

from src.core.models import ToolResult
from src.execution import DockerCommandExecutor

logger = structlog.get_logger(__name__)

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "run_command",
        "description": (
            "Execute a shell command in a disposable, network-disabled container. "
            "Use for running tests and checking syntax with preinstalled tools."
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
    """Disposable Docker command execution for agent tool calls."""

    def __init__(self, workspace_dir: str) -> None:
        self.workspace_dir = str(Path(workspace_dir).resolve())
        Path(self.workspace_dir).mkdir(parents=True, exist_ok=True)
        self.executor = DockerCommandExecutor(self.workspace_dir)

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
            logger.warning(
                "command_blocked",
                command_hash=hashlib.sha256(command.encode()).hexdigest()[:16],
                reason=reason,
            )
            return ToolResult(
                tool_name="run_command",
                success=False,
                output=None,
                error=f"Command blocked: {reason}",
            )

        command_hash = hashlib.sha256(command.encode()).hexdigest()[:16]
        logger.info("run_command", command_hash=command_hash, timeout=timeout)
        result = await asyncio.to_thread(self.executor.execute, command, timeout)
        logger.info(
            "command_complete",
            command_hash=command_hash,
            exit_code=result.exit_code,
            duration_ms=result.duration_ms,
            backend=result.backend,
        )
        return ToolResult(
            tool_name="run_command",
            success=result.success,
            output=result.model_dump(mode="json"),
            error=result.error,
        )
