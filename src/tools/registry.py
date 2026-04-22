"""Central tool registry that agents query for available tools and execute calls through."""

from __future__ import annotations

from typing import Any

import structlog

from src.core.models import ToolResult
from src.tools.filesystem import FileSystemTools
from src.tools.filesystem import TOOLS_SCHEMA as FS_TOOLS_SCHEMA
from src.tools.terminal import TerminalTools
from src.tools.terminal import TOOLS_SCHEMA as TERMINAL_TOOLS_SCHEMA

logger = structlog.get_logger(__name__)


class ToolRegistry:
    """Central registry for all tools.

    Agents query this to discover available tool schemas (for passing to the LLM)
    and to execute tool calls by name.
    """

    def __init__(self, workspace_dir: str) -> None:
        self.filesystem = FileSystemTools(workspace_dir)
        self.terminal = TerminalTools(workspace_dir)

        # Maps tool name -> (handler instance, schema dict)
        self._tools: dict[str, tuple[FileSystemTools | TerminalTools, dict[str, Any]]] = {}

        self._register_all()

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def _register_all(self) -> None:
        """Register every tool from every tool provider."""
        for schema in FS_TOOLS_SCHEMA:
            name = schema["name"]
            self._tools[name] = (self.filesystem, schema)
            logger.debug("tool_registered", tool=name, provider="filesystem")

        for schema in TERMINAL_TOOLS_SCHEMA:
            name = schema["name"]
            self._tools[name] = (self.terminal, schema)
            logger.debug("tool_registered", tool=name, provider="terminal")

        logger.info("tool_registry_ready", total_tools=len(self._tools))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_schemas(self, tool_names: list[str] | None = None) -> list[dict[str, Any]]:
        """Return tool schemas suitable for passing to the LLM.

        Args:
            tool_names: Optional list of tool names to include.  When
                ``None``, all registered schemas are returned.
        """
        if tool_names is None:
            return [schema for _, schema in self._tools.values()]

        schemas: list[dict[str, Any]] = []
        for name in tool_names:
            entry = self._tools.get(name)
            if entry is not None:
                schemas.append(entry[1])
            else:
                logger.warning("unknown_tool_requested", tool=name)
        return schemas

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        """Execute a tool by name, routing to the correct handler.

        Args:
            tool_name: The name of the registered tool.
            arguments: A dict of arguments matching the tool's parameter schema.

        Returns:
            A ``ToolResult`` with the output or error information.
        """
        entry = self._tools.get(tool_name)
        if entry is None:
            logger.error("tool_not_found", tool=tool_name)
            return ToolResult(
                tool_name=tool_name,
                success=False,
                output=None,
                error=f"Tool not found: {tool_name}",
            )

        handler, _schema = entry
        logger.info("tool_execute", tool=tool_name, arguments=list(arguments.keys()))

        return await handler.execute(tool_name, arguments)

    def get_tool_names(self) -> list[str]:
        """Return a sorted list of all registered tool names."""
        return sorted(self._tools.keys())
