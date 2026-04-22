"""Tests for CodingAgent and BaseAgent scaffolding."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from src.agents.coding import CodingAgent
from src.core.models import AgentType, LLMResponse, RAGContext, Task, ToolCall, ToolResult


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_llm(content: str = "", tool_calls: list[ToolCall] | None = None) -> MagicMock:
    llm = MagicMock()
    response = LLMResponse(
        content=content,
        tool_calls=tool_calls or [],
        model="qwen2.5-coder:7b",
        usage={},
        cost_usd=0.0,
    )
    llm.generate = AsyncMock(return_value=response)
    llm.embed = AsyncMock(return_value=[[0.1] * 768])
    return llm


def _make_rag(chunks: list[str] | None = None) -> MagicMock:
    rag = MagicMock()
    rag.retrieve = AsyncMock(return_value=RAGContext(
        chunks=chunks or [],
        sources=[],
        scores=[],
    ))
    return rag


def _make_tools(result: ToolResult | None = None) -> MagicMock:
    tools = MagicMock()
    tools.get_schemas = MagicMock(return_value=[])
    tools.get_tool_names = MagicMock(return_value=["read_file", "write_file"])
    tools.execute = AsyncMock(return_value=result or ToolResult(
        tool_name="write_file", success=True, output="written"
    ))
    return tools


def _make_task(desc: str = "Write a hello world function") -> Task:
    return Task(title="Test", description=desc)


# ── CodingAgent tests ─────────────────────────────────────────────────────────

class TestCodingAgent:
    @pytest.mark.asyncio
    async def test_run_returns_dict_on_plain_response(self) -> None:
        """Agent returns parsed output when LLM gives plain text (no tool calls)."""
        content = (
            "## Files Created\n"
            "- hello.py: Hello world function\n\n"
            "## Design Decisions\n"
            "- Simple function for clarity\n\n"
            "## Summary\n"
            "Created a simple hello world function."
        )
        llm = _make_llm(content=content)
        agent = CodingAgent(llm, _make_tools(), _make_rag())
        result = await agent.run(_make_task())

        assert result["type"] == "code_output"
        assert len(result["files_created"]) == 1
        assert result["files_created"][0]["path"] == "hello.py"
        assert "hello world" in result["summary"].lower()

    @pytest.mark.asyncio
    async def test_run_executes_tool_calls_then_returns(self) -> None:
        """Agent loops: first call has tool calls, second is plain text."""
        tool_call = ToolCall(tool_name="write_file", arguments={"file_path": "out.py", "content": "print('hi')"})
        plain_response = LLMResponse(
            content="## Files Created\n- out.py: Main file\n\n## Design Decisions\n- Keep it simple\n\n## Summary\nDone.",
            tool_calls=[],
            model="qwen2.5-coder:7b",
            usage={},
            cost_usd=0.0,
        )
        tool_response = LLMResponse(
            content="", tool_calls=[tool_call], model="qwen2.5-coder:7b", usage={}, cost_usd=0.0
        )

        llm = MagicMock()
        llm.generate = AsyncMock(side_effect=[tool_response, plain_response])
        llm.embed = AsyncMock(return_value=[[0.0] * 768])

        tools = _make_tools()
        agent = CodingAgent(llm, tools, _make_rag())
        result = await agent.run(_make_task())

        assert result["type"] == "code_output"
        tools.execute.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_run_returns_error_on_max_iterations(self) -> None:
        """Agent returns error dict when max_tool_iterations is exceeded."""
        tool_call = ToolCall(tool_name="read_file", arguments={"file_path": "x.py"})
        tool_response = LLMResponse(
            content="", tool_calls=[tool_call], model="test", usage={}, cost_usd=0.0
        )
        llm = MagicMock()
        llm.generate = AsyncMock(return_value=tool_response)
        llm.embed = AsyncMock(return_value=[[0.0] * 768])

        agent = CodingAgent(llm, _make_tools(), _make_rag())
        agent.max_tool_iterations = 2
        result = await agent.run(_make_task())

        assert "error" in result
        assert "Max tool iterations" in result["error"]

    @pytest.mark.asyncio
    async def test_run_catches_llm_exception(self) -> None:
        """Agent catches exceptions from the LLM and returns error dict."""
        llm = MagicMock()
        llm.generate = AsyncMock(side_effect=RuntimeError("LLM crashed"))
        llm.embed = AsyncMock(return_value=[[0.0] * 768])

        agent = CodingAgent(llm, _make_tools(), _make_rag())
        result = await agent.run(_make_task())

        assert "error" in result

    def test_parse_file_list_with_colon(self) -> None:
        section = "- src/main.py: Main module\n- utils.py: Utility functions"
        files = CodingAgent._parse_file_list(section)
        assert files[0] == {"path": "src/main.py", "description": "Main module"}
        assert files[1] == {"path": "utils.py", "description": "Utility functions"}

    def test_parse_file_list_without_colon(self) -> None:
        section = "- standalone.py"
        files = CodingAgent._parse_file_list(section)
        assert files[0] == {"path": "standalone.py", "description": ""}

    def test_system_prompt_contains_key_instructions(self) -> None:
        llm = _make_llm()
        agent = CodingAgent(llm, _make_tools(), _make_rag())
        prompt = agent.system_prompt
        assert "write_file" in prompt
        assert "type hints" in prompt.lower() or "docstring" in prompt.lower()

    def test_available_tools(self) -> None:
        llm = _make_llm()
        agent = CodingAgent(llm, _make_tools(), _make_rag())
        assert "write_file" in agent.available_tools
        assert "run_command" in agent.available_tools
