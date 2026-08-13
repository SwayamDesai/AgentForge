"""Coding agent - generates production-quality code from task descriptions."""

from __future__ import annotations

import re
from typing import Any

from src.core.models import AgentType
from src.core.llm import LLMProvider
from src.tools.registry import ToolRegistry
from src.rag.retriever import RAGRetriever
from src.agents.base import BaseAgent


class CodingAgent(BaseAgent):
    """Generates code based on task descriptions.

    Uses RAG for existing-codebase context and tools for file I/O and
    command execution.
    """

    def __init__(
        self,
        llm_provider: LLMProvider,
        tool_registry: ToolRegistry,
        rag_retriever: RAGRetriever,
        model_preference: str = "local",
        max_tool_iterations: int | None = None,
    ) -> None:
        super().__init__(
            AgentType.CODING,
            llm_provider,
            tool_registry,
            rag_retriever,
            model_preference,
            max_tool_iterations=max_tool_iterations,
        )

    # ------------------------------------------------------------------
    # Persona
    # ------------------------------------------------------------------

    @property
    def system_prompt(self) -> str:
        return (
            "You are a senior software engineer implementing a scoped repository change.\n\n"
            "RULES:\n"
            "1. Follow the supplied execution plan and repository conventions.\n"
            "2. Inspect relevant existing files before editing them.\n"
            "3. Use only the provided scoped tools such as write_file for changes and "
            "run_command for commands.\n"
            "   Supply a stable idempotency_key when repeating the same write.\n"
            "   Deletion, moves, a narrow GitHub file commit, and browser navigation may "
            "pause for explicit human approval; never claim they ran while pending or denied.\n"
            "4. Implement the complete behavior and add or update meaningful tests.\n"
            "5. Run the narrowest relevant test command before reporting completion.\n"
            "6. Never claim a file was changed unless a tool call actually changed it.\n"
            "7. Do not create placeholder implementations or unrelated files.\n\n"
            "Use type hints and concise docstrings when they improve the repository API.\n\n"
            "End your response with:\n"
            "## Files Changed\n"
            "- repository/relative/path: one-line description\n\n"
            "## Summary\n"
            "One sentence."
        )

    @property
    def available_tools(self) -> list[str]:
        return [
            "read_file",
            "write_file",
            "list_directory",
            "search_files",
            "run_command",
            "delete_file",
            "move_file",
            "create_or_update_file",
            "navigate",
        ]

    # ------------------------------------------------------------------
    # Output parsing
    # ------------------------------------------------------------------

    def _parse_output(self, content: str) -> dict[str, Any]:
        """Parse the coding agent's structured markdown output.

        Extracts *Files Created*, *Design Decisions*, and *Summary*
        sections from the markdown the LLM produces.
        """
        files_created = self._extract_section(content, "Files Changed")
        if not files_created:
            files_created = self._extract_section(content, "Files Created")
        design_decisions = self._extract_section(content, "Design Decisions")
        summary = self._extract_section(content, "Summary")

        return {
            "type": "code_output",
            "files_created": self._parse_file_list(files_created),
            "design_decisions": self._parse_bullet_list(design_decisions),
            "summary": summary.strip() if summary else content.strip(),
            "raw_output": content,
            "agent": self.agent_type.value,
            "total_cost_usd": self.total_cost,
        }

    # ------------------------------------------------------------------
    # Markdown helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_section(text: str, heading: str) -> str:
        """Return the body text under ``## <heading>`` up to the next heading."""
        pattern = rf"##\s+{re.escape(heading)}\s*\n(.*?)(?=\n##\s|\Z)"
        match = re.search(pattern, text, re.DOTALL)
        return match.group(1).strip() if match else ""

    @staticmethod
    def _parse_file_list(section: str) -> list[dict[str, str]]:
        """Parse lines like ``- path/to/file.py: Description``."""
        results: list[dict[str, str]] = []
        for line in section.splitlines():
            line = line.strip().lstrip("- ").strip()
            if not line:
                continue
            if ":" in line:
                path, description = line.split(":", 1)
                results.append(
                    {"path": path.strip(), "description": description.strip()}
                )
            else:
                results.append({"path": line, "description": ""})
        return results

    @staticmethod
    def _parse_bullet_list(section: str) -> list[str]:
        """Parse a markdown bullet list into plain strings."""
        items: list[str] = []
        for line in section.splitlines():
            line = line.strip().lstrip("- ").strip()
            if line:
                items.append(line)
        return items
