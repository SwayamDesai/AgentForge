"""Filesystem MCP server — sandboxed file operations + command execution for agents.

Run as a subprocess via stdio transport:
    python src/mcp/servers/filesystem_server.py /path/to/workspace

Exposes tools:
    read_file, write_file, list_directory, search_files,
    move_file, delete_file, run_command
"""

from __future__ import annotations

import fnmatch
import os
import shutil
import subprocess
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

# ── Workspace root (passed as CLI arg or env var) ────────────────────────────

_workspace: Path


def _init_workspace() -> None:
    global _workspace
    if len(sys.argv) > 1:
        _workspace = Path(sys.argv[1]).resolve()
    else:
        _workspace = Path(os.environ.get("WORKSPACE_DIR", "./workspace")).resolve()
    _workspace.mkdir(parents=True, exist_ok=True)


def _safe(path: str) -> Path:
    """Resolve *path* relative to workspace; raise if it escapes the sandbox."""
    resolved = (_workspace / path).resolve()
    try:
        resolved.relative_to(_workspace)
    except ValueError:
        raise PermissionError(
            f"Path '{path}' is outside the workspace '{_workspace}'"
        )
    return resolved


# ── MCP server ────────────────────────────────────────────────────────────────

mcp = FastMCP("filesystem")


@mcp.tool()
def read_file(file_path: str) -> str:
    """Read the full contents of a file inside the workspace.

    Args:
        file_path: Path relative to the workspace root.
    """
    p = _safe(file_path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")
    return p.read_text(encoding="utf-8", errors="replace")


@mcp.tool()
def write_file(file_path: str, content: str) -> str:
    """Write content to a file, creating parent directories as needed.

    Args:
        file_path: Path relative to the workspace root.
        content: Text content to write.
    """
    p = _safe(file_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to {file_path}"


@mcp.tool()
def list_directory(path: str = ".", recursive: bool = False) -> list[str]:
    """List entries in a directory.

    Args:
        path: Directory path relative to workspace root (default: workspace root).
        recursive: Whether to list recursively.
    """
    p = _safe(path)
    if not p.is_dir():
        raise NotADirectoryError(f"Not a directory: {path}")

    entries: list[str] = []
    if recursive:
        for item in sorted(p.rglob("*")):
            if any(
                part.startswith(".") or part in {"__pycache__", "node_modules", "venv"}
                for part in item.parts
            ):
                continue
            rel = item.relative_to(p)
            entries.append(f"{rel}/" if item.is_dir() else str(rel))
    else:
        for item in sorted(p.iterdir()):
            entries.append(f"{item.name}/" if item.is_dir() else item.name)
    return entries


@mcp.tool()
def search_files(pattern: str, path: str = ".") -> list[str]:
    """Search for files whose names match a glob pattern.

    Args:
        pattern: Glob pattern, e.g. '*.py' or '**/*.ts'.
        path: Directory to search (default: workspace root).
    """
    p = _safe(path)
    if not p.is_dir():
        raise NotADirectoryError(f"Not a directory: {path}")

    matches: list[str] = []
    for item in sorted(p.rglob("*")):
        if item.is_file() and fnmatch.fnmatch(item.name, pattern):
            try:
                item.resolve().relative_to(_workspace)
                matches.append(str(item.relative_to(p)))
            except ValueError:
                pass
    return matches


@mcp.tool()
def move_file(source: str, destination: str) -> str:
    """Move or rename a file within the workspace.

    Args:
        source: Source path relative to workspace root.
        destination: Destination path relative to workspace root.
    """
    src = _safe(source)
    dst = _safe(destination)
    if not src.exists():
        raise FileNotFoundError(f"Source not found: {source}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    return f"Moved {source} → {destination}"


@mcp.tool()
def delete_file(file_path: str) -> str:
    """Delete a file from the workspace.

    Args:
        file_path: Path relative to workspace root.
    """
    p = _safe(file_path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if p.is_dir():
        shutil.rmtree(p)
        return f"Deleted directory {file_path}"
    p.unlink()
    return f"Deleted {file_path}"


_BLOCKED_COMMANDS = ["rm -rf /", "mkfs", "dd if=", ":(){ :|:& };:", "shutdown", "reboot"]


@mcp.tool()
def run_command(command: str, timeout: int = 60) -> str:
    """Execute a shell command inside the workspace directory.

    Use for running tests (pytest), checking syntax, or installing packages.
    Commands run with the workspace as the working directory.

    Args:
        command: Shell command to run (e.g. 'pytest test_app.py -v').
        timeout: Max seconds to wait before killing the process (default 60).
    """
    for blocked in _BLOCKED_COMMANDS:
        if blocked in command:
            raise PermissionError(f"Blocked command pattern: {blocked}")
    if command.strip().startswith(("sudo ", "su ")):
        raise PermissionError("sudo/su not allowed")

    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=str(_workspace),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = result.stdout + result.stderr
        return output[:8000] if len(output) > 8000 else output
    except subprocess.TimeoutExpired:
        return f"Command timed out after {timeout}s"
    except Exception as exc:
        return f"Error running command: {exc}"


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _init_workspace()
    mcp.run(transport="stdio")
