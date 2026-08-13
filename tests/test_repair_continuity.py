"""A repair continues the implementer's conversation instead of restarting it."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agents.base import (
    MAX_CONVERSATION_CHARS,
    MAX_CONVERSATION_MESSAGES,
    BaseAgent,
    _bounded_conversation,
    _continued_messages,
)
from src.core.config import Settings
from src.core.models import AgentType, RAGContext, Task
from src.orchestrator.graph import Orchestrator
from src.orchestrator.planner import _default_plan


def _orchestrator(root: Path, retries: int = 1) -> Orchestrator:
    settings = Settings(
        workspace_dir=root,
        memory_enabled=False,
        max_agent_retries=retries,
        spec_enabled=False,
        localizer_enabled=False,
    )
    orchestrator = Orchestrator(settings, MagicMock(), MagicMock(), MagicMock())
    orchestrator.planner.plan = AsyncMock(
        side_effect=lambda task: [
            step.model_dump(mode="json") for step in _default_plan(task)
        ]
    )
    orchestrator.review_agent.run = AsyncMock(
        return_value={"approved": True, "comments": [], "summary": "Approved"}
    )
    orchestrator.security_agent.run = AsyncMock(
        return_value={"passed": True, "findings": [], "summary": "Passed"}
    )
    return orchestrator


def _container_result(exit_code: int, command: str) -> dict[str, Any]:
    return {
        "command": command,
        "success": exit_code == 0,
        "exit_code": exit_code,
        "timed_out": False,
        "stdout": "1 passed" if exit_code == 0 else "FAILED test_answer",
        "stderr": "" if exit_code == 0 else "assert 1 == 42",
        "error": None if exit_code == 0 else "Command exited with code 1",
        "passed": 1 if exit_code == 0 else 0,
        "failed": 0 if exit_code == 0 else 1,
        "errors": 0,
        "backend": "docker",
        "container_id": "container-1",
        "image": "agentforge-executor:py312",
        "image_id": "sha256:test-image",
        "duration_ms": 7,
    }


def _passing_static(commands: list[str]) -> dict[str, Any]:
    return {
        "commands": commands,
        "results": [],
        "success": True,
        "exit_code": 0,
        "stdout": "",
        "stderr": "",
        "timed_out": False,
        "error": None,
        "backend": "docker",
        "duration_ms": 3,
        "failed_command": None,
    }


@pytest.mark.asyncio
async def test_a_repair_attempt_continues_the_previous_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orchestrator = _orchestrator(tmp_path, retries=1)
    attempts: list[dict[str, Any]] = []

    async def coding(
        task: Task, tools: Any = None, conversation: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        attempts.append({"description": task.description, "conversation": conversation})
        value = 1 if conversation is None else 42
        await tools.execute(
            "write_file",
            {"file_path": "solution.py", "content": f"def answer():\n    return {value}\n"},
        )
        return {
            "summary": "attempt",
            "conversation": [
                {"role": "system", "content": "coder persona"},
                {"role": "user", "content": task.description},
                {"role": "assistant", "content": f"wrote {value}"},
            ],
        }

    orchestrator.coding_agent.run = AsyncMock(side_effect=coding)
    outcomes = [1, 0]
    monkeypatch.setattr(
        "src.orchestrator.graph._run_tests",
        AsyncMock(side_effect=lambda tools, command, *a, **k: _container_result(
            outcomes.pop(0), command
        )),
    )
    monkeypatch.setattr(
        "src.orchestrator.graph._run_static_checks",
        AsyncMock(side_effect=lambda tools, commands, timeout: _passing_static(commands)),
    )

    result = await orchestrator.run(Task(title="Repair", description="answer() -> 42"))

    assert result["status"] == "completed"
    assert len(attempts) == 2
    # First attempt starts fresh and carries the full brief.
    assert attempts[0]["conversation"] is None
    assert "answer() -> 42" in attempts[0]["description"]
    # Second attempt continues, and its turn is the failure only — the brief and
    # repository context are already in the carried conversation.
    assert attempts[1]["conversation"], "the repair must continue the conversation"
    assert any(
        message["content"] == "wrote 1"
        for message in attempts[1]["conversation"]
        if isinstance(message.get("content"), str)
    )
    assert "assert 1 == 42" in attempts[1]["description"]
    assert "answer() -> 42" not in attempts[1]["description"]
    assert "do not weaken the acceptance test" in attempts[1]["description"]


@pytest.mark.asyncio
async def test_an_agent_that_cannot_continue_still_repairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A double or agent returning no conversation falls back to a full brief."""
    orchestrator = _orchestrator(tmp_path, retries=1)
    descriptions: list[str] = []
    attempt = 0

    async def coding(task: Task, tools: Any = None) -> dict[str, Any]:
        nonlocal attempt
        attempt += 1
        descriptions.append(task.description)
        await tools.execute(
            "write_file",
            {"file_path": "solution.py", "content": f"VALUE = {attempt}\n"},
        )
        return {"summary": "attempt"}

    orchestrator.coding_agent.run = AsyncMock(side_effect=coding)
    outcomes = [1, 0]
    monkeypatch.setattr(
        "src.orchestrator.graph._run_tests",
        AsyncMock(side_effect=lambda tools, command, *a, **k: _container_result(
            outcomes.pop(0), command
        )),
    )
    monkeypatch.setattr(
        "src.orchestrator.graph._run_static_checks",
        AsyncMock(side_effect=lambda tools, commands, timeout: _passing_static(commands)),
    )

    result = await orchestrator.run(Task(title="Fallback", description="return 2"))

    assert result["status"] == "completed"
    # No conversation was returned, so the repair prompt repeats the brief.
    assert "return 2" in descriptions[1]
    assert "assert 1 == 42" in descriptions[1]


class _Probe(BaseAgent):
    @property
    def system_prompt(self) -> str:
        return "probe persona"

    @property
    def available_tools(self) -> list[str]:
        return []


def _probe(response_text: str = "done") -> tuple[_Probe, MagicMock]:
    llm = MagicMock()
    llm.generate = AsyncMock(
        return_value=SimpleNamespace(
            content=response_text, tool_calls=[], cost_usd=0.0, model="m", usage={}
        )
    )
    rag = MagicMock()
    rag.retrieve = AsyncMock(return_value=RAGContext(chunks=[], sources=[], scores=[]))
    tools = MagicMock()
    tools.get_schemas.return_value = []
    tools.get_tool_names.return_value = []
    return _Probe(AgentType.CODING, llm, tools, rag), llm


@pytest.mark.asyncio
async def test_continuing_skips_retrieval_and_appends_only_the_new_turn() -> None:
    agent, llm = _probe()
    prior = [
        {"role": "system", "content": "probe persona"},
        {"role": "user", "content": "original brief"},
        {"role": "assistant", "content": "first attempt"},
    ]

    result = await agent.run(
        Task(title="Continue", description="fix the failure"),
        conversation=prior,
    )

    sent = llm.generate.await_args.args[0]
    assert [item["role"] for item in sent] == ["system", "user", "assistant", "user"]
    assert sent[1]["content"] == "original brief"
    assert sent[-1]["content"] == "fix the failure"
    # Retrieval is skipped: the context it would add is already in the history.
    agent.rag.retrieve.assert_not_awaited()
    assert result["conversation"][-1]["content"] == "done"


@pytest.mark.asyncio
async def test_a_first_run_builds_the_brief_and_returns_a_conversation() -> None:
    agent, llm = _probe()

    result = await agent.run(Task(title="Fresh", description="do the thing"))

    agent.rag.retrieve.assert_awaited_once()
    assert result["conversation"][0]["role"] == "system"
    assert "do the thing" in result["conversation"][1]["content"]


def test_a_carried_conversation_keeps_the_brief_and_the_recent_turns() -> None:
    long_history = (
        [{"role": "system", "content": "persona"}]
        + [{"role": "user", "content": "the original brief"}]
        + [{"role": "user", "content": f"turn {index}"} for index in range(40)]
    )

    bounded = _bounded_conversation(long_history)

    # System and brief are pinned: they are the only statement of the goal.
    assert bounded[0]["content"] == "persona"
    assert bounded[1]["content"] == "the original brief"
    # The most recent turns are the ones kept, and the history is bounded.
    assert bounded[-1]["content"] == "turn 39"
    assert len(bounded) <= MAX_CONVERSATION_MESSAGES + 2


def _tool_history(exchanges: int) -> list[dict[str, Any]]:
    """Build a real tool-calling history via the agent's own appender."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "persona"},
        {"role": "user", "content": "the original brief"},
    ]
    for index in range(exchanges):
        response = SimpleNamespace(
            content="",
            tool_calls=[
                SimpleNamespace(
                    tool_name="read_file", arguments={"file_path": f"f{index}.py"}
                )
            ],
        )
        results = [SimpleNamespace(output=f"contents {index}")]
        messages = BaseAgent._append_tool_interaction(messages, response, results)
    return messages


def test_a_bounded_tool_history_never_orphans_a_tool_result() -> None:
    """An orphaned tool_result is rejected outright by every hosted provider."""
    bounded = _bounded_conversation(_tool_history(20))

    assert len(bounded) < len(_tool_history(20))
    for index, message in enumerate(bounded):
        content = message.get("content")
        is_tool_result = isinstance(content, list) and any(
            block.get("type") == "tool_result" for block in content
        )
        if not is_tool_result:
            continue
        previous = bounded[index - 1]
        assert previous["role"] == "assistant"
        assert any(
            block.get("type") == "tool_use" for block in previous["content"]
        ), "a tool_result must follow the assistant turn that requested it"


def test_a_bounded_tool_history_still_carries_the_brief() -> None:
    bounded = _bounded_conversation(_tool_history(20))

    assert bounded[0]["role"] == "system"
    assert bounded[1]["content"] == "the original brief"


def test_an_oversized_tool_history_is_trimmed_at_exchange_boundaries() -> None:
    history = [
        {"role": "system", "content": "persona"},
        {"role": "user", "content": "the original brief"},
    ]
    for index in range(6):
        response = SimpleNamespace(
            content="",
            tool_calls=[SimpleNamespace(tool_name="read_file", arguments={"i": index})],
        )
        history = BaseAgent._append_tool_interaction(
            history, response, [SimpleNamespace(output="y" * 20_000)]
        )

    bounded = _bounded_conversation(history)

    assert len(json.dumps(bounded)) <= MAX_CONVERSATION_CHARS
    assert bounded[1]["content"] == "the original brief"
    if len(bounded) > 2:
        assert bounded[2]["role"] == "assistant"


def test_an_oversized_conversation_is_trimmed_by_bytes_too() -> None:
    huge = [{"role": "system", "content": "persona"}] + [
        {"role": "user", "content": "x" * 20_000} for _ in range(6)
    ]

    bounded = _bounded_conversation(huge)

    assert len(json.dumps(bounded)) <= MAX_CONVERSATION_CHARS
    assert bounded[0]["content"] == "persona"


def test_continued_messages_preserves_order_and_adds_the_instruction() -> None:
    prior = [
        {"role": "system", "content": "persona"},
        {"role": "user", "content": "brief"},
    ]

    messages = _continued_messages(prior, Task(title="t", description="next"))

    assert messages[:2] == prior
    assert messages[-1] == {"role": "user", "content": "next"}


def test_an_empty_conversation_bounds_to_nothing() -> None:
    assert _bounded_conversation([]) == []


@pytest.mark.asyncio
async def test_an_attempt_that_wrote_nothing_is_retried_not_abandoned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model turn that returned prose instead of a tool call is retryable.

    Observed on a live run: the coder fell back to a local model that emitted no
    tool call, so the attempt changed nothing.  That is a gate that did not pass,
    not a broken system.
    """
    orchestrator = _orchestrator(tmp_path, retries=1)
    attempts = 0

    async def coding(task: Task, tools: Any = None, **kwargs: Any) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            # Reads, then answers in prose: nothing is written.
            await tools.execute("read_file", {"file_path": "solution.py"})
            return {"summary": "I would add the function"}
        await tools.execute(
            "write_file", {"file_path": "solution.py", "content": "VALUE = 1\n"}
        )
        return {"summary": "implemented"}

    orchestrator.coding_agent.run = AsyncMock(side_effect=coding)
    monkeypatch.setattr(
        "src.orchestrator.graph._run_tests",
        AsyncMock(side_effect=lambda tools, command, *a, **k: _container_result(0, command)),
    )
    monkeypatch.setattr(
        "src.orchestrator.graph._run_static_checks",
        AsyncMock(side_effect=lambda tools, commands, timeout: _passing_static(commands)),
    )

    result = await orchestrator.run(Task(title="Empty", description="add a value"))

    assert result["status"] == "completed"
    assert attempts == 2
    assert result["retry_counts"] == {"coding": 1}
    assert [item["gate"] for item in result["progress_history"]] == ["coding"]


@pytest.mark.asyncio
async def test_an_attempt_that_keeps_writing_nothing_is_blocked_with_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orchestrator = _orchestrator(tmp_path, retries=1)
    attempts = 0

    async def coding(task: Task, tools: Any = None, **kwargs: Any) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        await tools.execute("read_file", {"file_path": "solution.py"})
        return {"summary": "still just talking"}

    orchestrator.coding_agent.run = AsyncMock(side_effect=coding)
    monkeypatch.setattr(
        "src.orchestrator.graph._run_static_checks",
        AsyncMock(side_effect=lambda tools, commands, timeout: _passing_static(commands)),
    )

    result = await orchestrator.run(Task(title="Empty", description="add a value"))

    assert result["status"] == "blocked"
    # Two identical empty attempts are a stall, which is the more actionable
    # reason, and it names the gate that produced it.
    assert "no progress" in result["error"]
    assert "coding gate" in result["error"]
    assert attempts == 2
    assert result["agent_results"]["coding"]["summary"] == "still just talking"
