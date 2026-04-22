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
            env={"WORKSPACE_DIR": workspace},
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
                env={"WORKSPACE_DIR": workspace},
            )
            logger.info("mcp_playwright_connected")
        else:
            logger.info("mcp_playwright_skipped", reason="PLAYWRIGHT_ENABLED=false")

        logger.info("mcp_ready", total_tools=len(self._tools))

    async def stop(self) -> None:
        """Disconnect from all MCP servers and shut down subprocesses."""
        try:
            await self._exit_stack.__aexit__(None, None, None)
        except Exception as exc:
            logger.warning("mcp_stop_error", error=str(exc))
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
            logger.info("mcp_tool_ok", tool=tool_name)
            return ToolResult(tool_name=tool_name, success=True, output=output)
        except Exception as exc:
            logger.error("mcp_tool_error", tool=tool_name, error=str(exc))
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
    ) -> None:
        """Start a server subprocess and create a persistent MCP session."""
        import os
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        full_env = {**os.environ, **(env or {})}

        params = StdioServerParameters(command=command, args=args, env=full_env)

        try:
            read, write = await self._exit_stack.enter_async_context(
                stdio_client(params)
            )
            session: Any = await self._exit_stack.enter_async_context(
                ClientSession(read, write)
            )
            await session.initialize()

            # Discover tools and register them
            tools_resp = await session.list_tools()
            for tool in tools_resp.tools:
                self._tools[tool.name] = (session, tool)
                self._schemas[tool.name] = _mcp_tool_to_schema(tool)
                logger.debug("mcp_tool_registered", server=name, tool=tool.name)

            logger.info("mcp_server_connected", server=name, tools=len(tools_resp.tools))

        except Exception as exc:
            logger.error("mcp_server_connect_failed", server=name, error=str(exc))
            # Non-fatal — agent continues without this server's tools


# ── Per-task workspace isolation ─────────────────────────────────────────────


class TaskWorkspaceProxy:
    """Routes filesystem tool calls to a per-task subdirectory.

    Every task gets its own ``workspace/<task_id>/`` directory so files from
    different tasks never interfere.  Path arguments to filesystem tools are
    transparently prefixed with ``<task_id>/``; ``push_workspace_files`` is
    handled locally so GitHub sees clean paths (no task_id prefix in the repo).

    All other tools (GitHub, Playwright) pass through unchanged.
    """

    _PATH_TOOLS: dict[str, list[str]] = {
        "read_file": ["file_path"],
        "write_file": ["file_path"],
        "list_directory": ["path"],
        "search_files": ["path"],
        "move_file": ["source", "destination"],
        "delete_file": ["file_path"],
        "screenshot": ["output_path"],
    }

    def __init__(
        self,
        manager: "MCPClientManager",
        task_id: str,
        workspace_root: Path,
    ) -> None:
        self._manager = manager
        self._prefix = task_id
        self._task_dir = (workspace_root / task_id).resolve()
        self._task_dir.mkdir(parents=True, exist_ok=True)
        logger.info("task_workspace_created", task_id=task_id, path=str(self._task_dir))

    def get_tool_names(self) -> list[str]:
        return self._manager.get_tool_names()

    def get_schemas(self, tool_names: list[str] | None = None) -> list[dict[str, Any]]:
        return self._manager.get_schemas(tool_names)

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> "ToolResult":
        arguments = dict(arguments)

        if tool_name in self._PATH_TOOLS:
            for arg in self._PATH_TOOLS[tool_name]:
                if arg in arguments and isinstance(arguments[arg], str):
                    arguments[arg] = self._prefix_path(arguments[arg])
                elif arg not in arguments:
                    # Default missing path args to the task directory so that a
                    # model omitting the path still scopes to the right workspace.
                    arguments[arg] = self._prefix

        elif tool_name == "run_command" and "command" in arguments:
            cmd = arguments["command"].strip()
            if not cmd.startswith("cd "):
                arguments["command"] = f"cd {self._task_dir} && {cmd}"

        elif tool_name == "push_workspace_files":
            return await self._push_task_files(arguments)

        return await self._manager.execute(tool_name, arguments)

    def _prefix_path(self, path: str) -> str:
        if not path or path in (".", self._prefix):
            return self._prefix
        if path.startswith(f"{self._prefix}/"):
            return path
        return f"{self._prefix}/{path.lstrip('/')}"

    async def _push_task_files(self, args: dict[str, Any]) -> "ToolResult":
        """Read files from task workspace and push them without the task_id prefix."""
        repo_name = args.get("repo_name", "")
        commit_message = args.get("commit_message", "")
        branch = args.get("branch", "")
        file_pattern = args.get("file_pattern", "*.py")

        pushed: list[str] = []
        failed: list[str] = []

        for path in sorted(self._task_dir.rglob(file_pattern)):
            if not path.is_file():
                continue
            rel = str(path.relative_to(self._task_dir))
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
                result = await self._manager.execute("create_or_update_file", {
                    "repo_name": repo_name,
                    "file_path": rel,
                    "content": content,
                    "commit_message": commit_message,
                    "branch": branch,
                })
                (pushed if result.success else failed).append(
                    rel if result.success else f"{rel}: {result.error}"
                )
            except Exception as exc:
                failed.append(f"{rel}: {exc}")

        from src.core.models import ToolResult as _ToolResult
        return _ToolResult(
            tool_name="push_workspace_files",
            success=len(failed) == 0,
            output={"pushed": pushed, "failed": failed, "total": len(pushed)},
        )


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
