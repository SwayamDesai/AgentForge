"""Spec agent — turns a task description into an executable acceptance test.

The lifecycle's other gates answer "is this change well formed?".  This agent
exists to answer "is this the change that was asked for?", by authoring a test
that fails before the change and must pass after it.  A task whose acceptance
cannot be expressed as a test is reported as underspecified rather than
implemented on a guess.
"""

from __future__ import annotations

import re
from typing import Any

from src.agents.base import BaseAgent
from src.core.llm import LLMProvider
from src.core.models import AgentType
from src.rag.retriever import RAGRetriever
from src.tools.registry import ToolRegistry


class SpecAgent(BaseAgent):
    """Writes one failing acceptance test for the requested behavior."""

    def __init__(
        self,
        llm_provider: LLMProvider,
        tool_registry: ToolRegistry,
        rag_retriever: RAGRetriever,
        model_preference: str = "cloud",
        max_tool_iterations: int | None = None,
    ) -> None:
        super().__init__(
            AgentType.TESTING,
            llm_provider,
            tool_registry,
            rag_retriever,
            model_preference,
            max_tool_iterations=max_tool_iterations,
        )

    @property
    def system_prompt(self) -> str:
        return (
            "You are a senior test engineer. Your only job is to express the "
            "requested behavior as one executable test that FAILS today.\n\n"
            "RULES:\n"
            "1. Inspect the repository first so the test matches real module paths, "
            "fixtures, and conventions.\n"
            "2. Write exactly one test file, or add to one existing test file, using "
            "write_file. Nothing else may be modified.\n"
            "3. Do NOT implement the behavior. Do NOT edit production code. The test "
            "must fail because the behavior is missing, not because the test is wrong.\n"
            "4. Prefer the narrowest possible assertion of the requested outcome.\n"
            "5. Do not write tests that assert on internal implementation details.\n"
            "6. Reporting the task underspecified is a last resort, not an option to "
            "reach for. If the description names any observable outcome — a return "
            "value, an exception, a status code, a written file — it IS specifiable: "
            "write the test. You write the assertion yourself, so the absence of an "
            "existing test is never a reason to refuse.\n"
            "7. Only report it underspecified when there is genuinely no observable "
            "outcome to assert, or the outcome is already true today.\n\n"
            "End your response with:\n"
            "## Acceptance Test\n"
            "- path: tests/test_example.py\n"
            "- command: python -m pytest -q tests/test_example.py\n\n"
            "## Behavior\n"
            "One sentence describing exactly what must become true.\n\n"
            "Only if there is genuinely nothing observable to assert, end with:\n"
            "## Underspecified\n"
            "One sentence naming the outcome that is missing from the request."
        )

    @property
    def available_tools(self) -> list[str]:
        # Read broadly, write only the test, run only to confirm it fails.
        return ["read_file", "list_directory", "search_files", "write_file", "run_command"]

    def _parse_output(self, content: str) -> dict[str, Any]:
        underspecified = self._extract_section(content, "Underspecified")
        acceptance = self._extract_section(content, "Acceptance Test")
        fields = self._parse_fields(acceptance)
        return {
            "type": "spec_output",
            "underspecified": underspecified.strip() or None,
            "test_path": fields.get("path"),
            "test_command": fields.get("command"),
            "behavior": self._extract_section(content, "Behavior").strip() or None,
            "raw_output": content,
            "agent": self.agent_type.value,
            "total_cost_usd": self.total_cost,
        }

    @staticmethod
    def _extract_section(text: str, heading: str) -> str:
        pattern = rf"##\s+{re.escape(heading)}\s*\n(.*?)(?=\n##\s|\Z)"
        match = re.search(pattern, text, re.DOTALL)
        return match.group(1).strip() if match else ""

    @staticmethod
    def _parse_fields(section: str) -> dict[str, str]:
        fields: dict[str, str] = {}
        for line in section.splitlines():
            cleaned = line.strip().lstrip("-* ").strip()
            if ":" not in cleaned:
                continue
            key, value = cleaned.split(":", 1)
            key = key.strip().lower()
            if key in {"path", "command"}:
                fields[key] = value.strip().strip("`")
        return fields
