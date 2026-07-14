"""Versioned AST symbol chunking with deterministic, crash-safe fallbacks."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src.repository.languages import EXTENSION_MAP

CHUNKER_VERSION = "4"

_TREE_SITTER_LANGUAGES = {
    "javascript": "javascript",
    "typescript": "typescript",
    "go": "go",
    "rust": "rust",
    "java": "java",
    "ruby": "ruby",
    "c": "c",
    "cpp": "cpp",
    "csharp": "c_sharp",
    "swift": "swift",
    "kotlin": "kotlin",
    "scala": "scala",
    "shell": "bash",
}


@dataclass(frozen=True)
class _Symbol:
    start: int
    end: int
    name: str | None
    node_type: str
    parent: str | None
    depth: int


class CodeChunker:
    """Create bounded AST chunks with exact one-based line evidence."""

    def __init__(
        self,
        chunk_size: int = 60,
        overlap: int = 10,
        mode: Literal["ast", "line"] = "ast",
    ) -> None:
        if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
            raise ValueError("Invalid chunk size or overlap")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.mode = mode

    def chunk(self, code: str, file_path: str) -> list[dict[str, Any]]:
        language = EXTENSION_MAP.get(Path(file_path).suffix.lower(), "unknown")
        lines = code.splitlines(keepends=True)
        if not lines:
            return []
        if self.mode == "line":
            return self._bounded_chunks(
                lines,
                file_path,
                language,
                0,
                len(lines),
                strategy="line-window",
                parser_status="disabled_for_ablation",
                symbol=None,
            )
        if language == "python":
            symbols, parser_status = self._python_symbols(code)
            strategy = "python-ast"
        elif language in _TREE_SITTER_LANGUAGES:
            symbols, parser_status = self._isolated_tree_sitter_symbols(
                code, _TREE_SITTER_LANGUAGES[language]
            )
            strategy = "tree-sitter-isolated"
        else:
            symbols, parser_status = [], "unsupported"
            strategy = "line-fallback"
        if parser_status != "parsed" or not symbols:
            status = "parsed_no_symbols" if parser_status == "parsed" else parser_status
            return self._bounded_chunks(
                lines,
                file_path,
                language,
                0,
                len(lines),
                strategy="line-fallback",
                parser_status=status,
                symbol=None,
            )

        intervals: list[tuple[int, int, _Symbol | None]] = []
        for symbol in symbols:
            descendants = [
                item
                for item in symbols
                if item.depth > symbol.depth
                and item.start >= symbol.start
                and item.end <= symbol.end
            ]
            header_end = min((item.start for item in descendants), default=symbol.end)
            if header_end > symbol.start:
                intervals.append((symbol.start, header_end, symbol))
        covered = [False] * len(lines)
        for start, end, _symbol in intervals:
            for index in range(max(0, start), min(end, len(lines))):
                covered[index] = True
        gap_start: int | None = None
        for index in range(len(lines) + 1):
            is_gap = index < len(lines) and not covered[index]
            if is_gap and gap_start is None:
                gap_start = index
            elif not is_gap and gap_start is not None:
                owner = min(
                    (
                        symbol
                        for symbol in symbols
                        if symbol.start <= gap_start and symbol.end >= index
                    ),
                    key=lambda item: item.end - item.start,
                    default=None,
                )
                intervals.append((gap_start, index, owner))
                gap_start = None

        chunks: list[dict[str, Any]] = []
        for start, end, symbol in sorted(
            intervals, key=lambda item: (item[0], item[1], item[2] is None)
        ):
            chunks.extend(
                self._bounded_chunks(
                    lines,
                    file_path,
                    language,
                    start,
                    end,
                    strategy=strategy,
                    parser_status="parsed",
                    symbol=symbol,
                )
            )
        return chunks

    @staticmethod
    def _python_symbols(code: str) -> tuple[list[_Symbol], str]:
        try:
            root = ast.parse(code)
        except SyntaxError:
            return [], "syntax_error"
        symbols: list[_Symbol] = []

        def visit(node: ast.AST, parent: str | None, depth: int) -> None:
            is_symbol = isinstance(
                node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            )
            current_parent = parent
            child_depth = depth
            if is_symbol and node.end_lineno is not None:
                decorators = getattr(node, "decorator_list", [])
                start = min(
                    [node.lineno - 1]
                    + [decorator.lineno - 1 for decorator in decorators]
                )
                symbols.append(
                    _Symbol(
                        start=start,
                        end=node.end_lineno,
                        name=node.name,
                        node_type=type(node).__name__,
                        parent=parent,
                        depth=depth,
                    )
                )
                current_parent = node.name
                child_depth += 1
            for child in ast.iter_child_nodes(node):
                visit(child, current_parent, child_depth)

        visit(root, None, 0)
        return sorted(symbols, key=lambda item: (item.start, item.end)), "parsed"

    @staticmethod
    def _isolated_tree_sitter_symbols(
        code: str, grammar: str
    ) -> tuple[list[_Symbol], str]:
        """Contain native parser crashes in a short-lived subprocess."""
        try:
            result = subprocess.run(
                [sys.executable, "-m", "src.rag.tree_sitter_worker", grammar],
                input=code,
                text=True,
                capture_output=True,
                check=False,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            return [], "parser_unavailable"
        if result.returncode == 2:
            return [], "syntax_error"
        if result.returncode != 0:
            return [], "parser_crash"
        try:
            return [_Symbol(**item) for item in json.loads(result.stdout)], "parsed"
        except (json.JSONDecodeError, TypeError, ValueError):
            return [], "parser_invalid_output"

    def _bounded_chunks(
        self,
        lines: list[str],
        file_path: str,
        language: str,
        start: int,
        end: int,
        *,
        strategy: str,
        parser_status: str,
        symbol: _Symbol | None,
    ) -> list[dict[str, Any]]:
        chunks: list[dict[str, Any]] = []
        position = start
        while position < end:
            chunk_end = min(position + self.chunk_size, end)
            text = "".join(lines[position:chunk_end]).rstrip("\n")
            if text.strip():
                chunks.append(
                    {
                        "content": text,
                        "metadata": {
                            "file_path": file_path,
                            "start_line": position + 1,
                            "end_line": chunk_end,
                            "language": language,
                            "chunk_type": "symbol" if symbol else "lines",
                            "chunk_strategy": strategy,
                            "parser_status": parser_status,
                            "symbol": symbol.name if symbol else None,
                            "node_type": symbol.node_type if symbol else None,
                            "parent_symbol": symbol.parent if symbol else None,
                        },
                    }
                )
            if chunk_end >= end:
                break
            position += self.chunk_size - self.overlap
        return chunks
