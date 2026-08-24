"""File-system tools that agents can invoke for reading, writing, and searching files."""

from __future__ import annotations

import fnmatch
import re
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
    {
        "name": "search_code",
        "description": (
            "Search file contents and return 'path:line: text' matches. Use this "
            "to locate a symbol, error message or call site instead of reading "
            "files one at a time."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Text to find. A literal substring unless regex is true.",
                },
                "path": {
                    "type": "string",
                    "description": "Directory to search in (default: workspace root)",
                    "default": ".",
                },
                "file_glob": {
                    "type": "string",
                    "description": "Only search files whose name matches this glob (e.g. '*.py')",
                    "default": "*",
                },
                "regex": {
                    "type": "boolean",
                    "description": "Treat pattern as a regular expression",
                    "default": False,
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum matches to return (default 50)",
                    "default": 50,
                },
            },
            "required": ["pattern"],
        },
    },
]

# Directories whose contents are never the change under test, and which dominate
# a recursive walk if included.
_SKIP_DIRECTORIES = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "venv",
}
# A minified bundle or generated blob is one enormous line; matching it teaches
# the agent nothing and would return an unreadable result.
_MAX_SEARCHED_LINE_LENGTH = 2_000
_MAX_SEARCHED_FILES = 5_000

_PROTECTED_PARTS = {".env", ".git", ".ssh", ".aws", ".gnupg", "credentials", "secrets"}
_PROTECTED_FILENAMES = {"id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"}
_PROTECTED_SUFFIXES = {".pem", ".key", ".p12", ".pfx"}


def _is_protected(relative: Path) -> bool:
    """True when a workspace-relative path holds secrets or repository metadata.

    Shared by path validation and the content search so a file the agent may not
    read directly cannot have its contents returned a line at a time instead.
    """
    parts = [part.lower() for part in relative.parts]
    filename = parts[-1] if parts else ""
    return (
        any(part in _PROTECTED_PARTS or part.startswith(".env.") for part in parts)
        or filename in _PROTECTED_FILENAMES
        or Path(filename).suffix in _PROTECTED_SUFFIXES
    )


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
        if _is_protected(resolved.relative_to(self.workspace_dir)):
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
            "search_code": self.search_code,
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

    async def search_code(
        self,
        pattern: str,
        path: str = ".",
        file_glob: str = "*",
        regex: bool = False,
        max_results: int = 50,
    ) -> ToolResult:
        """Return ``path:line: text`` matches for *pattern* across file contents.

        Without this an agent can only locate code by guessing filenames and
        reading whole files, which is affordable in a small repository and
        hopeless in a large one.

        The pattern is a literal substring by default.  Regular expressions are
        opt-in because a pathological pattern can backtrack for a very long time,
        and this runs in-process: the default cannot stall a run, and the opt-in
        path is bounded by the per-line length cap below.
        """
        resolved = self._validate_path(path)

        if not resolved.is_dir():
            return ToolResult(
                tool_name="search_code",
                success=False,
                output=None,
                error=f"Not a directory: {path}",
            )

        if regex:
            try:
                expression = re.compile(pattern)
            except re.error as exc:
                return ToolResult(
                    tool_name="search_code",
                    success=False,
                    output=None,
                    error=f"Invalid regular expression: {exc}",
                )
            matched = lambda line: expression.search(line) is not None  # noqa: E731
        else:
            matched = lambda line: pattern in line  # noqa: E731

        limit = max(1, min(int(max_results), 200))
        matches: list[str] = []
        scanned = 0
        truncated = False

        try:
            for item in sorted(resolved.rglob("*")):
                if len(matches) >= limit or scanned >= _MAX_SEARCHED_FILES:
                    truncated = True
                    break
                relative = item.relative_to(resolved)
                if any(part in _SKIP_DIRECTORIES for part in relative.parts):
                    continue
                # A symlink can point outside the workspace even when its own
                # path looks legitimate.
                if item.is_symlink() or not item.is_file():
                    continue
                if not fnmatch.fnmatch(item.name, file_glob):
                    continue
                try:
                    inside = item.resolve().relative_to(self.workspace_dir)
                except ValueError:
                    continue
                if _is_protected(inside):
                    continue
                try:
                    content = item.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    # Binary or unreadable: not source the agent can act on.
                    continue
                scanned += 1
                for number, line in enumerate(content.splitlines(), start=1):
                    if len(line) > _MAX_SEARCHED_LINE_LENGTH or not matched(line):
                        continue
                    matches.append(f"{relative}:{number}: {line.strip()[:300]}")
                    if len(matches) >= limit:
                        truncated = True
                        break
        except OSError as exc:
            return ToolResult(
                tool_name="search_code",
                success=False,
                output=None,
                error=f"Search failed: {exc}",
            )

        logger.info(
            "search_code",
            pattern=pattern[:80],
            path=str(resolved),
            matches=len(matches),
            files_scanned=scanned,
            truncated=truncated,
        )
        return ToolResult(
            tool_name="search_code",
            success=True,
            output={
                "matches": matches,
                "files_scanned": scanned,
                # Reported so the agent narrows the query rather than concluding
                # that what it did not see does not exist.
                "truncated": truncated,
            },
        )
