"""Documentation agent — generates README, docstrings, and usage examples."""

from __future__ import annotations

import re
from typing import Any

from src.core.models import AgentType
from src.core.llm import LLMProvider
from src.tools.registry import ToolRegistry
from src.rag.retriever import RAGRetriever
from src.agents.base import BaseAgent


class DocumentationAgent(BaseAgent):
    """Reads all generated code and produces high-quality documentation.

    Uses Ollama locally to save money.
    """

    def __init__(
        self,
        llm_provider: LLMProvider,
        tool_registry: ToolRegistry,
        rag_retriever: RAGRetriever,
        model_preference: str = "local",
    ) -> None:
        super().__init__(
            AgentType.DOCUMENTATION,
            llm_provider,
            tool_registry,
            rag_retriever,
            model_preference,
        )

    @property
    def system_prompt(self) -> str:
        return (
            "You are a technical writer and senior software engineer. "
            "You produce clear, accurate, and useful documentation.\n\n"
            "Process:\n"
            "1. Use list_directory to find all generated files\n"
            "2. Use read_file to read each file thoroughly\n"
            "3. Generate or update documentation:\n"
            "   a) README.md — project overview, installation, usage, API reference\n"
            "   b) Add missing docstrings to functions and classes\n"
            "   c) Create usage examples where appropriate\n"
            "4. Use write_file to save all documentation\n\n"
            "README structure:\n"
            "```markdown\n"
            "# Project Name\n\n"
            "One-line description.\n\n"
            "## What It Does\n"
            "2-3 sentence explanation of purpose and functionality.\n\n"
            "## Installation\n"
            "```bash\n"
            "# step-by-step install commands\n"
            "```\n\n"
            "## Usage\n"
            "```python\n"
            "# minimal working example\n"
            "```\n\n"
            "## API Reference\n"
            "| Function/Class | Description | Parameters | Returns |\n"
            "|---|---|---|---|\n\n"
            "## Configuration\n"
            "Environment variables and config options.\n\n"
            "## Examples\n"
            "Concrete usage examples.\n"
            "```\n\n"
            "Docstring format (Google style for Python):\n"
            "```python\n"
            'def my_func(x: int, y: str) -> bool:\n'
            '    """Summary line.\n\n'
            '    Args:\n'
            '        x: Description of x.\n'
            '        y: Description of y.\n\n'
            '    Returns:\n'
            '        Description of return value.\n\n'
            '    Raises:\n'
            '        ValueError: When input is invalid.\n'
            '    """\n'
            "```\n\n"
            "After completing all documentation, output:\n\n"
            "## Files Created/Updated\n"
            "- path/to/file: Description\n\n"
            "## Summary\n"
            "What documentation was generated."
        )

    @property
    def available_tools(self) -> list[str]:
        return ["read_file", "write_file", "list_directory"]

    def _parse_output(self, content: str) -> dict[str, Any]:
        files_section = _extract_section(content, "Files Created/Updated")
        summary = _extract_section(content, "Summary")

        return {
            "type": "documentation_result",
            "files_updated": _parse_file_list(files_section),
            "summary": summary.strip() if summary else content.strip(),
            "raw_output": content,
            "agent": self.agent_type.value,
            "total_cost_usd": self.total_cost,
        }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _extract_section(text: str, heading: str) -> str:
    pattern = rf"##\s+{re.escape(heading)}\s*\n(.*?)(?=\n##\s|\Z)"
    match = re.search(pattern, text, re.DOTALL)
    return match.group(1).strip() if match else ""


def _parse_file_list(section: str) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    for line in section.splitlines():
        line = line.strip().lstrip("- ").strip()
        if not line:
            continue
        if ":" in line:
            path, desc = line.split(":", 1)
            results.append({"path": path.strip(), "description": desc.strip()})
        else:
            results.append({"path": line, "description": ""})
    return results
