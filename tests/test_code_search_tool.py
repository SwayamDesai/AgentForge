"""Content search: the tool that lets an agent find code it cannot name.

Without it an agent locates code by guessing filenames and reading whole files,
which works in a twelve-file fixture and fails in a real repository.  These tests
pin the behaviour that makes it usable and the boundaries that keep it safe.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tools.filesystem import FileSystemTools
from src.tools.governance import CONTRACTS, ToolActor, _ALLOWED_BY_ACTOR


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "store").mkdir()
    (tmp_path / "store" / "pagination.py").write_text(
        "def page_count(total, size):\n    return total // size\n",
        encoding="utf-8",
    )
    (tmp_path / "store" / "views.py").write_text(
        "from .pagination import page_count\n\nPAGE_COUNT = page_count(10, 3)\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text("page_count is documented here\n", encoding="utf-8")
    return tmp_path


@pytest.mark.asyncio
async def test_a_symbol_is_found_across_files_with_line_numbers(repo: Path) -> None:
    tools = FileSystemTools(str(repo))

    result = await tools.search_code(pattern="page_count")

    assert result.success
    matches = result.output["matches"]
    # Every call site, not just the definition, and each one addressable.
    assert any(item.startswith("store/pagination.py:1:") for item in matches)
    assert any(item.startswith("store/views.py:1:") for item in matches)
    assert any(item.startswith("store/views.py:3:") for item in matches)
    assert any(item.startswith("README.md:1:") for item in matches)
    assert result.output["truncated"] is False


@pytest.mark.asyncio
async def test_the_search_can_be_narrowed_to_one_file_type(repo: Path) -> None:
    tools = FileSystemTools(str(repo))

    result = await tools.search_code(pattern="page_count", file_glob="*.py")

    matches = result.output["matches"]
    assert matches
    assert all(item.split(":")[0].endswith(".py") for item in matches)
    assert not any(item.startswith("README.md") for item in matches)


@pytest.mark.asyncio
async def test_the_pattern_is_literal_unless_regex_is_requested(repo: Path) -> None:
    """A literal default means a stray '(' is a search, not a crash."""
    tools = FileSystemTools(str(repo))

    literal = await tools.search_code(pattern="page_count(10, 3)")
    assert literal.success
    assert len(literal.output["matches"]) == 1

    # The same text as a regular expression is a group, so it matches the calls
    # only where the literal characters appear -- proving the flag is honoured.
    grouped = await tools.search_code(pattern=r"page_count\(\d+", regex=True)
    assert grouped.success
    assert len(grouped.output["matches"]) == 1


@pytest.mark.asyncio
async def test_an_invalid_regular_expression_is_reported_not_raised(repo: Path) -> None:
    tools = FileSystemTools(str(repo))

    result = await tools.search_code(pattern="page_count(", regex=True)

    assert result.success is False
    assert "Invalid regular expression" in str(result.error)


@pytest.mark.asyncio
async def test_secrets_cannot_be_read_one_line_at_a_time(repo: Path) -> None:
    """A file the agent may not open must not leak through the search."""
    (repo / ".env").write_text("GROQ_API_KEY=sk-live-not-a-real-key-000000\n", encoding="utf-8")
    (repo / "deploy").mkdir()
    (repo / "deploy" / "server.pem").write_text("page_count private key\n", encoding="utf-8")
    tools = FileSystemTools(str(repo))

    result = await tools.search_code(pattern="page_count")
    everything = await tools.search_code(pattern="", regex=True)

    assert not any(".env" in item for item in result.output["matches"])
    assert not any(".pem" in item for item in everything.output["matches"])


@pytest.mark.asyncio
async def test_repository_metadata_and_build_noise_are_not_searched(repo: Path) -> None:
    (repo / ".git").mkdir()
    (repo / ".git" / "COMMIT_EDITMSG").write_text("page_count fix\n", encoding="utf-8")
    (repo / "node_modules").mkdir()
    (repo / "node_modules" / "lib.py").write_text("page_count = 1\n", encoding="utf-8")
    tools = FileSystemTools(str(repo))

    matches = (await tools.search_code(pattern="page_count")).output["matches"]

    assert not any(".git" in item or "node_modules" in item for item in matches)


@pytest.mark.asyncio
async def test_a_result_cap_is_reported_rather_than_silently_applied(repo: Path) -> None:
    """Truncation the agent cannot see reads as 'this is everything'."""
    (repo / "wide.py").write_text("page_count\n" * 200, encoding="utf-8")
    tools = FileSystemTools(str(repo))

    result = await tools.search_code(pattern="page_count", max_results=5)

    assert len(result.output["matches"]) == 5
    assert result.output["truncated"] is True


@pytest.mark.asyncio
async def test_a_generated_single_line_bundle_is_not_returned(repo: Path) -> None:
    (repo / "bundle.js").write_text("x" * 3_000 + "page_count", encoding="utf-8")
    tools = FileSystemTools(str(repo))

    matches = (await tools.search_code(pattern="page_count")).output["matches"]

    assert not any(item.startswith("bundle.js") for item in matches)


@pytest.mark.asyncio
async def test_the_search_cannot_escape_the_workspace(repo: Path) -> None:
    tools = FileSystemTools(str(repo))

    with pytest.raises(PermissionError):
        await tools.search_code(pattern="page_count", path="..")


def test_the_tool_is_contracted_and_read_only() -> None:
    contract = CONTRACTS["search_code"]

    assert contract.effect.value == "read"
    assert contract.approval_required is False
    # Both agents that have to locate code get it; the verifier still may not read.
    assert "search_code" in _ALLOWED_BY_ACTOR[ToolActor.SPEC]
    assert "search_code" in _ALLOWED_BY_ACTOR[ToolActor.IMPLEMENTER]
    assert "search_code" not in _ALLOWED_BY_ACTOR[ToolActor.VERIFIER]


def test_unknown_arguments_are_rejected() -> None:
    """Fail closed: a hallucinated argument must not be silently dropped."""
    from pydantic import ValidationError

    model = CONTRACTS["search_code"].arguments_model
    model(pattern="x")
    with pytest.raises(ValidationError):
        model(pattern="x", depth=3)
