"""File-system tools that agents can invoke for reading, writing, and searching files."""

from __future__ import annotations

import fnmatch
from pathlib import Path
from typing import Any

import structlog

from src.core.models import ToolResult

logger = structlog.get_logger(__name__)

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "read_file",
        "description": "Read the contents of a file",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path to the file to read",
                },
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write content to a file. Creates parent directories if needed.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path to write to",
                },
                "content": {
                    "type": "string",
                    "description": "Content to write",
                },
            },
            "required": ["file_path", "content"],
        },
    },
    {
        "name": "list_directory",
        "description": "List files and directories at a path",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Directory path",
                },
                "recursive": {
                    "type": "boolean",
                    "description": "List recursively",
                    "default": False,
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "search_files",
        "description": "Search for files matching a glob pattern",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Glob pattern to match (e.g. '*.py', '**/*.ts')",
                },
                "path": {
                    "type": "string",
                    "description": "Directory to search in (default: workspace root)",
                    "default": ".",
                },
            },
            "required": ["pattern"],
        },
    },
]


class FileSystemTools:
    """Sandboxed file-system operations for agent tool calls."""

    def __init__(self, workspace_dir: str) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()

    # ------------------------------------------------------------------
    # Security
    # ------------------------------------------------------------------

    def _validate_path(self, path: str) -> Path:
        """Resolve *path* and ensure it is within the workspace directory.

        Raises ``PermissionError`` on directory-traversal attempts.
        """
        # Resolve relative to workspace so agents can use relative paths
        resolved = (self.workspace_dir / path).resolve()
        try:
            resolved.relative_to(self.workspace_dir)
        except ValueError:
            raise PermissionError(
                f"Path '{path}' resolves to '{resolved}' which is outside "
                f"the workspace '{self.workspace_dir}'"
            )
        relative_parts = [part.lower() for part in resolved.relative_to(self.workspace_dir).parts]
        filename = relative_parts[-1] if relative_parts else ""
        if (
            any(
                part in {".env", ".git", ".ssh", ".aws", ".gnupg", "credentials", "secrets"}
                or part.startswith(".env.")
                for part in relative_parts
            )
            or filename in {"id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"}
            or Path(filename).suffix in {".pem", ".key", ".p12", ".pfx"}
        ):
            raise PermissionError("Protected secret or repository metadata path")
        return resolved

    # ------------------------------------------------------------------
    # Router
    # ------------------------------------------------------------------

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        """Route a tool call to the appropriate handler method."""
        handler_map = {
            "read_file": self.read_file,
            "write_file": self.write_file,
            "list_directory": self.list_directory,
            "search_files": self.search_files,
        }

        handler = handler_map.get(tool_name)
        if handler is None:
            return ToolResult(
                tool_name=tool_name,
                success=False,
                output=None,
                error=f"Unknown filesystem tool: {tool_name}",
            )

        try:
            return await handler(**arguments)
        except PermissionError as exc:
            logger.warning("path_security_violation", tool=tool_name, error=str(exc))
            return ToolResult(
                tool_name=tool_name,
                success=False,
                output=None,
                error=str(exc),
            )
        except Exception as exc:
            logger.error("filesystem_tool_error", tool=tool_name, error=str(exc))
            return ToolResult(
                tool_name=tool_name,
                success=False,
                output=None,
                error=str(exc),
            )

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    async def read_file(self, file_path: str) -> ToolResult:
        """Read and return the full contents of a file."""
        try:
            resolved = self._validate_path(file_path)
        except PermissionError as exc:
            return ToolResult(
                tool_name="read_file",
                success=False,
                output=None,
                error=str(exc),
            )

        if not resolved.is_file():
            return ToolResult(
                tool_name="read_file",
                success=False,
                output=None,
                error=f"File not found: {file_path}",
            )

        try:
            content = resolved.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return ToolResult(
                tool_name="read_file",
                success=False,
                output=None,
                error=f"Failed to read file: {exc}",
            )

        logger.info("read_file", path=str(resolved), size=len(content))
        return ToolResult(
            tool_name="read_file",
            success=True,
            output=content,
        )

    async def write_file(self, file_path: str, content: str) -> ToolResult:
        """Write *content* to a file, creating parent directories as needed."""
        try:
            resolved = self._validate_path(file_path)
        except PermissionError as exc:
            return ToolResult(
                tool_name="write_file",
                success=False,
                output=None,
                error=str(exc),
            )

        try:
            resolved.parent.mkdir(parents=True, exist_ok=True)
            resolved.write_text(content, encoding="utf-8")
        except OSError as exc:
            return ToolResult(
                tool_name="write_file",
                success=False,
                output=None,
                error=f"Failed to write file: {exc}",
            )

        logger.info("write_file", path=str(resolved), size=len(content))
        return ToolResult(
            tool_name="write_file",
            success=True,
            output=f"Successfully wrote {len(content)} characters to {file_path}",
        )

    async def list_directory(self, path: str, recursive: bool = False) -> ToolResult:
        """List entries in a directory."""
        resolved = self._validate_path(path)

        if not resolved.is_dir():
            return ToolResult(
                tool_name="list_directory",
                success=False,
                output=None,
                error=f"Not a directory: {path}",
            )

        entries: list[str] = []
        try:
            if recursive:
                for item in sorted(resolved.rglob("*")):
                    # Skip hidden and common noise directories
                    if any(part.startswith(".") or part in {"node_modules", "__pycache__", "venv"} for part in item.parts):
                        continue
                    rel = item.relative_to(resolved)
                    suffix = "/" if item.is_dir() else ""
                    entries.append(f"{rel}{suffix}")
            else:
                for item in sorted(resolved.iterdir()):
                    suffix = "/" if item.is_dir() else ""
                    entries.append(f"{item.name}{suffix}")
        except OSError as exc:
            return ToolResult(
                tool_name="list_directory",
                success=False,
                output=None,
                error=f"Failed to list directory: {exc}",
            )

        logger.info("list_directory", path=str(resolved), count=len(entries))
        return ToolResult(
            tool_name="list_directory",
            success=True,
            output=entries,
        )

    async def search_files(self, pattern: str, path: str = ".") -> ToolResult:
        """Search for files whose names match a glob *pattern*."""
        resolved = self._validate_path(path)

        if not resolved.is_dir():
            return ToolResult(
                tool_name="search_files",
                success=False,
                output=None,
                error=f"Not a directory: {path}",
            )

        matches: list[str] = []
        try:
            for item in sorted(resolved.rglob("*")):
                if item.is_file() and fnmatch.fnmatch(item.name, pattern):
                    # Validate that match is still inside workspace
                    try:
                        item.resolve().relative_to(self.workspace_dir)
                    except ValueError:
                        continue
                    matches.append(str(item.relative_to(resolved)))
        except OSError as exc:
            return ToolResult(
                tool_name="search_files",
                success=False,
                output=None,
                error=f"Search failed: {exc}",
            )

        logger.info("search_files", pattern=pattern, path=str(resolved), matches=len(matches))
        return ToolResult(
            tool_name="search_files",
            success=True,
            output=matches,
        )
