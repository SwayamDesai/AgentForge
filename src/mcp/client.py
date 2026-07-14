"""MCPClientManager — connects to MCP servers and exposes a ToolRegistry-compatible interface.

Usage
-----
    manager = MCPClientManager(settings)
    await manager.start()
    # ... use in agents ...
    await manager.stop()

Or as an async context manager:
    async with MCPClientManager(settings) as manager:
        ...

The manager starts these MCP servers as stdio subprocesses:
    - filesystem  (always on)
    - github      (when GITHUB_TOKEN is set)
    - playwright  (when PLAYWRIGHT_ENABLED=true)

It implements the same interface as ToolRegistry so agents work with either.
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, TYPE_CHECKING

import structlog

from src.core.models import ToolResult

if TYPE_CHECKING:
    from src.core.config import Settings

logger = structlog.get_logger(__name__)

# Paths to server scripts (resolved relative to this file)
_SERVERS_DIR = Path(__file__).parent / "servers"


class MCPClientManager:
    """Manages stdio connections to one or more MCP servers.

    Implements the same duck-type interface as ToolRegistry:
      - get_tool_names() -> list[str]
      - get_schemas(names) -> list[dict]
      - execute(name, args) -> ToolResult
    """

    def __init__(self, settings: "Settings") -> None:
        self.settings = settings
        self._exit_stack = AsyncExitStack()
        # tool_name -> (session, mcp_tool_object)
        self._tools: dict[str, tuple[Any, Any]] = {}
        # tool_name -> anthropic-style schema dict
        self._schemas: dict[str, dict[str, Any]] = {}
        self._errlog, self._owns_errlog = _subprocess_errlog()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Start all configured MCP servers and connect to them."""
        await self._exit_stack.__aenter__()

        workspace = str(self.settings.workspace_dir)

        # Filesystem — always on
        await self._connect(
            name="filesystem",
            command=sys.executable,
            args=[str(_SERVERS_DIR / "filesystem_server.py"), workspace],
            env={"WORKSPACE_DIR": workspace, **self._execution_env()},
        )

        # GitHub — only when a token is configured
        if self.settings.github_token:
            await self._connect(
                name="github",
                command=sys.executable,
                args=[str(_SERVERS_DIR / "github_server.py"), workspace],
                env={"GITHUB_TOKEN": self.settings.github_token, "WORKSPACE_DIR": workspace},
            )
            logger.info("mcp_github_connected")
        else:
            logger.info("mcp_github_skipped", reason="GITHUB_TOKEN not set")

        # Playwright — only when explicitly enabled
        if self.settings.playwright_enabled:
            await self._connect(
                name="playwright",
                command=sys.executable,
                args=[str(_SERVERS_DIR / "playwright_server.py"), workspace],
                env={"WORKSPACE_DIR": workspace, **self._execution_env()},
            )
            logger.info("mcp_playwright_connected")
        else:
            logger.info("mcp_playwright_skipped", reason="PLAYWRIGHT_ENABLED=false")

        logger.info("mcp_ready", total_tools=len(self._tools))

    async def start_filesystem_only(self, workspace: Path) -> None:
        """Start task-rooted filesystem/terminal and optional browser servers."""
        task_root = workspace.expanduser().resolve()
        if not task_root.is_dir():
            raise ValueError(f"Task workspace does not exist: {task_root}")
        await self._exit_stack.__aenter__()
        await self._connect(
            name="filesystem",
            command=sys.executable,
            args=[str(_SERVERS_DIR / "filesystem_server.py"), str(task_root)],
            env={"WORKSPACE_DIR": str(task_root), **self._execution_env()},
            required=True,
        )
        if self.settings.playwright_enabled:
            await self._connect(
                name="playwright",
                command=sys.executable,
                args=[str(_SERVERS_DIR / "playwright_server.py"), str(task_root)],
                env={"WORKSPACE_DIR": str(task_root), **self._execution_env()},
                # Browser automation is optional; repository tools remain usable
                # when the local browser runtime is not installed.
                required=False,
            )

    async def create_filesystem_scope(self, workspace: Path) -> "TaskToolScope":
        """Create an independently-lived, task-rooted MCP capability."""
        manager = MCPClientManager(self.settings)
        await manager.start_filesystem_only(workspace)
        return TaskToolScope(manager, workspace, owns_manager=True, external_manager=self)

    def _execution_env(self) -> dict[str, str]:
        """Serialize only non-secret container policy for the MCP subprocess."""
        return {
            "EXECUTION_CONTAINER_IMAGE": self.settings.execution_container_image,
            "EXECUTION_CPU_LIMIT": str(self.settings.execution_cpu_limit),
            "EXECUTION_MEMORY_MB": str(self.settings.execution_memory_mb),
            "EXECUTION_PIDS_LIMIT": str(self.settings.execution_pids_limit),
            "EXECUTION_TMPFS_MB": str(self.settings.execution_tmpfs_mb),
            "EXECUTION_MAX_TIMEOUT_SECONDS": str(
                self.settings.execution_max_timeout_seconds
            ),
            "EXECUTION_MAX_OUTPUT_BYTES": str(self.settings.execution_max_output_bytes),
            "EXECUTION_MAX_CONCURRENCY": str(self.settings.execution_max_concurrency),
            "EXECUTION_LEASE_DIR": str(
                self.settings.execution_lease_dir.expanduser().resolve()
            ),
        }

    async def stop(self) -> None:
        """Disconnect from all MCP servers and shut down subprocesses."""
        try:
            await self._exit_stack.__aexit__(None, None, None)
        except Exception as exc:
            logger.warning("mcp_stop_error", error=str(exc))
        if self._owns_errlog and not self._errlog.closed:
            self._errlog.close()
        logger.info("mcp_stopped")

    async def __aenter__(self) -> "MCPClientManager":
        await self.start()
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.stop()

    # ── ToolRegistry-compatible interface ─────────────────────────────────────

    def get_tool_names(self) -> list[str]:
        """Return a sorted list of all registered tool names."""
        return sorted(self._tools.keys())

    def get_schemas(self, tool_names: list[str] | None = None) -> list[dict[str, Any]]:
        """Return Anthropic-style tool schemas for the requested tools.

        When *tool_names* is None, all registered schemas are returned.
        """
        if tool_names is None:
            return list(self._schemas.values())
        return [self._schemas[n] for n in tool_names if n in self._schemas]

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        """Execute a tool by routing the call to the correct MCP server."""
        entry = self._tools.get(tool_name)
        if entry is None:
            return ToolResult(
                tool_name=tool_name,
                success=False,
                output=None,
                error=f"Tool not found in any MCP server: {tool_name}",
            )

        session, _tool = entry
        logger.info("mcp_tool_call", tool=tool_name, args=list(arguments.keys()))

        try:
            result = await session.call_tool(tool_name, arguments=arguments)
            # MCP result.content is a list of TextContent / ImageContent
            output: Any = _extract_content(result.content)
            is_error = bool(getattr(result, "isError", False))
            if isinstance(output, dict) and output.get("success") is False:
                is_error = True
            if is_error:
                error = output.get("error") if isinstance(output, dict) else str(output)
                logger.warning(
                    "mcp_tool_failed",
                    tool=tool_name,
                    error_type="remote_tool_error",
                )
                return ToolResult(tool_name=tool_name, success=False, output=output, error=error)
            logger.info("mcp_tool_ok", tool=tool_name)
            return ToolResult(tool_name=tool_name, success=True, output=output)
        except Exception as exc:
            logger.error(
                "mcp_tool_error", tool=tool_name, error_type=type(exc).__name__
            )
            return ToolResult(
                tool_name=tool_name,
                success=False,
                output=None,
                error=str(exc),
            )

    # ── Internal helpers ──────────────────────────────────────────────────────

    async def _connect(
        self,
        name: str,
        command: str,
        args: list[str],
        env: dict[str, str] | None = None,
        required: bool = False,
    ) -> None:
        """Start a server subprocess and create a persistent MCP session."""
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        full_env = _sanitized_subprocess_env(env)

        params = StdioServerParameters(command=command, args=args, env=full_env)

        try:
            read, write = await self._exit_stack.enter_async_context(
                # Celery replaces sys.stderr with LoggingProxy, which cannot be
                # passed to a subprocess because it has no file descriptor.
                stdio_client(params, errlog=self._errlog)
            )
            session: Any = await self._exit_stack.enter_async_context(
                ClientSession(read, write)
            )
            await session.initialize()

            # Discover tools and register them
            tools_resp = await session.list_tools()
            duplicates = sorted({tool.name for tool in tools_resp.tools} & self._tools.keys())
            if duplicates:
                raise RuntimeError(f"Duplicate MCP tool names: {', '.join(duplicates)}")
            for tool in tools_resp.tools:
                self._tools[tool.name] = (session, tool)
                self._schemas[tool.name] = _mcp_tool_to_schema(tool)
                logger.debug("mcp_tool_registered", server=name, tool=tool.name)

            logger.info("mcp_server_connected", server=name, tools=len(tools_resp.tools))

        except Exception as exc:
            logger.error(
                "mcp_server_connect_failed",
                server=name,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            if required:
                raise
            # Optional integrations are non-fatal.


def _subprocess_errlog() -> tuple[Any, bool]:
    """Return a real file-backed stream suitable for MCP child stderr."""
    candidate = sys.__stderr__
    try:
        if candidate is not None:
            candidate.fileno()
            return candidate, False
    except (AttributeError, OSError, ValueError):
        pass
    return open(os.devnull, "w", encoding="utf-8"), True


# ── Per-task workspace isolation ─────────────────────────────────────────────


class TaskToolScope:
    """A capability object backed by an MCP server rooted at one task directory.

    This is path isolation, not an OS security sandbox. Commands still require
    container isolation before this system can safely execute untrusted code.
    """

    def __init__(self, manager: Any, task_dir: Path, owns_manager: bool = False, external_manager: Any = None) -> None:
        self._manager = manager
        self._task_dir = task_dir.resolve()
        self._owns_manager = owns_manager
        self._external_manager = external_manager

    def get_tool_names(self) -> list[str]:
        names = set(self._manager.get_tool_names())
        if self._external_manager:
            names.update(self._external_manager.get_tool_names())
        return sorted(names)

    def get_schemas(self, tool_names: list[str] | None = None) -> list[dict[str, Any]]:
        names = tool_names or self.get_tool_names()
        local = set(self._manager.get_tool_names())
        schemas = self._manager.get_schemas([name for name in names if name in local])
        if self._external_manager:
            schemas += self._external_manager.get_schemas([name for name in names if name not in local])
        return schemas

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        if tool_name in self._manager.get_tool_names():
            return await self._manager.execute(tool_name, arguments)
        if self._external_manager:
            return await self._external_manager.execute(tool_name, arguments)
        return ToolResult(tool_name=tool_name, success=False, output=None, error="Tool unavailable")

    async def close(self) -> None:
        if self._owns_manager:
            await self._manager.stop()


# ── Utilities ─────────────────────────────────────────────────────────────────

def _mcp_tool_to_schema(tool: Any) -> dict[str, Any]:
    """Convert an MCP Tool object to an Anthropic/Ollama tool schema dict."""
    # tool.inputSchema is already a JSON Schema dict
    input_schema = tool.inputSchema if hasattr(tool, "inputSchema") else {}
    if isinstance(input_schema, str):
        try:
            input_schema = json.loads(input_schema)
        except Exception:
            input_schema = {}

    return {
        "name": tool.name,
        "description": tool.description or "",
        "parameters": input_schema,
    }


def _extract_content(content: list[Any]) -> Any:
    """Flatten MCP content blocks into a plain Python value."""
    if not content:
        return ""
    texts = []
    for block in content:
        if hasattr(block, "text"):
            texts.append(block.text)
        elif hasattr(block, "data"):
            texts.append(f"<image data={block.data[:40]}...>")
        else:
            texts.append(str(block))

    if len(texts) == 1:
        # Try to parse single JSON string as a richer object
        try:
            return json.loads(texts[0])
        except Exception:
            return texts[0]
    return "\n".join(texts)


def _sanitized_subprocess_env(
    explicit: dict[str, str] | None = None,
) -> dict[str, str]:
    """Return a minimal MCP subprocess environment with no ambient secrets."""
    import os

    result = {
        key: os.environ[key]
        for key in ("PATH", "PYTHONPATH", "LANG", "LC_ALL")
        if os.environ.get(key)
    }
    result.update(explicit or {})
    import tempfile

    isolated_home = Path(tempfile.gettempdir()) / "agentforge-mcp-home"
    isolated_home.mkdir(mode=0o700, parents=True, exist_ok=True)
    result["HOME"] = str(isolated_home)
    return result
