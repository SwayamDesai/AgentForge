"""Test agent — generates and runs tests for code produced by the coding agent."""

from __future__ import annotations

import re
from typing import Any

from src.core.models import AgentType
from src.core.llm import LLMProvider
from src.tools.registry import ToolRegistry
from src.rag.retriever import RAGRetriever
from src.agents.base import BaseAgent


class TestAgent(BaseAgent):
    """Generates comprehensive tests and executes them.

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
            AgentType.TESTING,
            llm_provider,
            tool_registry,
            rag_retriever,
            model_preference,
        )

    @property
    def system_prompt(self) -> str:
        return (
            "You are a test engineer. The code and ACTUAL pytest output are "
            "provided in the task description. Report the results accurately.\n\n"
            "Read the '## Actual Test Results' section from the task description "
            "and report what you find. Do NOT call any tools.\n\n"
            "Output EXACTLY this format:\n\n"
            "## Test Files\n"
            "- test_filename.py: Description\n\n"
            "## Test Results\n"
            "PASSED: <n> | FAILED: <n> | ERRORS: <n>\n\n"
            "## Coverage Estimate\n"
            "<percentage>% — brief explanation\n\n"
            "## Summary\n"
            "What was tested and any notable findings."
        )

    @property
    def available_tools(self) -> list[str]:
        return []

    def _parse_output(self, content: str) -> dict[str, Any]:
        test_files = _extract_section(content, "Test Files")
        results_section = _extract_section(content, "Test Results")
        coverage_section = _extract_section(content, "Coverage Estimate")
        summary = _extract_section(content, "Summary")

        passed, failed, errors = _parse_test_counts(results_section)
        coverage = _parse_coverage(coverage_section)

        return {
            "type": "test_result",
            "test_files": _parse_file_list(test_files),
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "all_passed": failed == 0 and errors == 0,
            "coverage_estimate": coverage,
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


def _parse_test_counts(section: str) -> tuple[int, int, int]:
    """Extract PASSED/FAILED/ERRORS counts from the results section."""
    passed = failed = errors = 0
    # "PASSED: n | FAILED: n" format
    m = re.search(r"PASSED\s*:\s*(\d+)", section, re.IGNORECASE)
    if m:
        passed = int(m.group(1))
    m = re.search(r"FAILED\s*:\s*(\d+)", section, re.IGNORECASE)
    if m:
        failed = int(m.group(1))
    m = re.search(r"ERRORS?\s*:\s*(\d+)", section, re.IGNORECASE)
    if m:
        errors = int(m.group(1))
    # pytest native output: "22 passed", "3 failed", "1 error"
    if passed == 0:
        m = re.search(r"(\d+)\s+passed", section, re.IGNORECASE)
        if m:
            passed = int(m.group(1))
    if failed == 0:
        m = re.search(r"(\d+)\s+failed", section, re.IGNORECASE)
        if m:
            failed = int(m.group(1))
    if errors == 0:
        m = re.search(r"(\d+)\s+error", section, re.IGNORECASE)
        if m:
            errors = int(m.group(1))
    return passed, failed, errors


def _parse_coverage(section: str) -> str:
    if not section:
        return "unknown"
    m = re.search(r"(\d+(?:\.\d+)?%)", section)
    return m.group(1) if m else section.strip()[:50]
