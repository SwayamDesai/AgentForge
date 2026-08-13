"""Localizer agent — chooses which files the implementer should look at.

Retrieval and the repository map produce candidates deterministically; this
agent only ranks and prunes them.  It is given no tools on purpose: it must not
be able to act on a candidate list it is still deciding, and a ranking step has
nothing to execute.
"""

from __future__ import annotations

import json
import re
from typing import Any

from src.agents.base import BaseAgent
from src.core.llm import LLMProvider
from src.core.models import AgentType
from src.rag.retriever import RAGRetriever
from src.tools.registry import ToolRegistry

MAX_SHORTLIST = 8


class LocalizerAgent(BaseAgent):
    """Ranks candidate files for a task without touching the workspace."""

    def __init__(
        self,
        llm_provider: LLMProvider,
        tool_registry: ToolRegistry,
        rag_retriever: RAGRetriever,
        model_preference: str = "local",
        max_tool_iterations: int | None = None,
    ) -> None:
        super().__init__(
            AgentType.ORCHESTRATOR,
            llm_provider,
            tool_registry,
            rag_retriever,
            model_preference,
            max_tool_iterations=max_tool_iterations,
        )

    @property
    def system_prompt(self) -> str:
        return (
            "You choose which existing files a developer should read and edit for a "
            "task. Candidate files and retrieved code are provided in the task "
            "description. Do NOT call any tools.\n\n"
            "Rank only files that plausibly need reading or editing, most relevant "
            "first. Prefer production modules over tests unless the task is about "
            "tests. Never invent a path that is not in the candidates.\n\n"
            "Output ONLY this JSON object:\n"
            '{"files": ["path/one.py", "path/two.py"], "reason": "one sentence"}'
        )

    @property
    def available_tools(self) -> list[str]:
        return []

    def _parse_output(self, content: str) -> dict[str, Any]:
        parsed = self._extract_json(content)
        files: list[str] = []
        if isinstance(parsed, dict) and isinstance(parsed.get("files"), list):
            for item in parsed["files"]:
                if isinstance(item, str) and item.strip():
                    files.append(item.strip())
        return {
            "type": "localization",
            "files": files[:MAX_SHORTLIST],
            "reason": str(parsed.get("reason", "")) if isinstance(parsed, dict) else "",
            "raw_output": content,
            "agent": self.agent_type.value,
            "total_cost_usd": self.total_cost,
        }

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any] | None:
        for candidate in (text, *_json_blocks(text)):
            try:
                parsed = json.loads(candidate)
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(parsed, dict):
                return parsed
        return None


def _json_blocks(text: str) -> list[str]:
    blocks: list[str] = []
    fenced = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
    if fenced:
        blocks.append(fenced.group(1))
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        blocks.append(brace.group(0))
    return blocks
