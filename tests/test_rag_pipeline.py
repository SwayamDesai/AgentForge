"""Versioned deterministic chunking tests."""

from types import SimpleNamespace
from unittest.mock import patch

from src.rag.chunking import CHUNKER_VERSION, CodeChunker
from src.repository.languages import EXTENSION_MAP


def test_language_map_covers_supported_code() -> None:
    for extension in (".py", ".js", ".ts", ".go", ".rs", ".java"):
        assert extension in EXTENSION_MAP


def test_chunker_is_versioned_and_deterministic() -> None:
    chunker = CodeChunker(chunk_size=4, overlap=1)
    code = "def first():\n    return 1\n\ndef second():\n    return 2\n"
    first = chunker.chunk(code, "src/example.py")
    second = chunker.chunk(code, "src/example.py")
    assert CHUNKER_VERSION
    assert first == second
    assert [item["metadata"]["start_line"] for item in first] == [1, 4]


def test_large_chunk_has_bounded_overlap() -> None:
    chunks = CodeChunker(chunk_size=10, overlap=2).chunk(
        "\n".join(f"value_{index} = {index}" for index in range(30)), "data.py"
    )
    assert len(chunks) == 4
    assert all(len(item["content"].splitlines()) <= 10 for item in chunks)


def test_invalid_chunk_configuration_is_rejected() -> None:
    import pytest

    with pytest.raises(ValueError):
        CodeChunker(chunk_size=10, overlap=10)


def test_tree_sitter_chunks_nested_symbols_with_owned_parent_tail() -> None:
    code = (
        "class Outer:\n"
        "    def one(self):\n"
        "        def inner():\n"
        "            return 'héllo'\n"
        "        return inner()\n"
    )
    chunks = CodeChunker().chunk(code, "nested.py")
    by_start = {chunk["metadata"]["start_line"]: chunk for chunk in chunks}
    assert by_start[1]["metadata"]["symbol"] == "Outer"
    assert by_start[2]["metadata"]["symbol"] == "one"
    assert by_start[3]["metadata"]["parent_symbol"] == "one"
    assert by_start[5]["metadata"]["symbol"] == "one"
    covered = {
        line
        for chunk in chunks
        for line in range(
            chunk["metadata"]["start_line"], chunk["metadata"]["end_line"] + 1
        )
    }
    assert covered == {1, 2, 3, 4, 5}


def test_decorated_unicode_symbol_and_malformed_fallback_are_explicit() -> None:
    valid = "@decorator\ndef café():\n    return 1\n"
    chunks = CodeChunker().chunk(valid, "unicode.py")
    assert chunks[0]["metadata"]["symbol"] == "café"
    assert chunks[0]["metadata"]["chunk_strategy"] == "python-ast"
    malformed = CodeChunker().chunk("def broken(:\n  pass\n", "broken.py")
    assert all(
        item["metadata"]["chunk_strategy"] == "line-fallback" for item in malformed
    )
    assert all(
        item["metadata"]["parser_status"] == "syntax_error" for item in malformed
    )


def test_oversized_symbol_is_bounded_and_deterministic() -> None:
    code = "def large():\n" + "".join(f"    value_{i} = {i}\n" for i in range(40))
    chunker = CodeChunker(chunk_size=10, overlap=2)
    first = chunker.chunk(code, "large.py")
    assert first == chunker.chunk(code, "large.py")
    assert all(len(item["content"].splitlines()) <= 10 for item in first)
    assert all(item["metadata"]["symbol"] == "large" for item in first)


def test_typescript_tree_sitter_worker_returns_symbol_metadata() -> None:
    chunks = CodeChunker().chunk(
        "export function parseConfig(value) { return value; }\n", "src/parser.ts"
    )
    assert chunks[0]["metadata"]["chunk_strategy"] == "tree-sitter-isolated"
    assert chunks[0]["metadata"]["symbol"] == "parseConfig"


def test_native_parser_crash_degrades_one_file_to_line_chunks() -> None:
    with patch(
        "src.rag.chunking.subprocess.run",
        return_value=SimpleNamespace(returncode=-11, stdout="", stderr="segfault"),
    ):
        chunks = CodeChunker().chunk("function parse() { return 1; }\n", "parser.js")
    assert chunks[0]["metadata"]["chunk_strategy"] == "line-fallback"
    assert chunks[0]["metadata"]["parser_status"] == "parser_crash"


def test_line_window_ablation_is_explicit_and_bounded() -> None:
    chunks = CodeChunker(chunk_size=3, overlap=1, mode="line").chunk(
        "def one():\n    return 1\n\ndef two():\n    return 2\n", "sample.py"
    )
    assert all(item["metadata"]["chunk_strategy"] == "line-window" for item in chunks)
    assert all(item["metadata"]["symbol"] is None for item in chunks)
    assert all(len(item["content"].splitlines()) <= 3 for item in chunks)
