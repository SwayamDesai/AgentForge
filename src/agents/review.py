"""Review agent - reviews code for correctness, style, performance, and maintainability."""

from __future__ import annotations

import json
import re
from typing import Any

from src.core.models import AgentType, ReviewComment, Severity
from src.core.llm import LLMProvider
from src.tools.registry import ToolRegistry
from src.rag.retriever import RAGRetriever
from src.agents.base import BaseAgent


class ReviewAgent(BaseAgent):
    """Reviews code for correctness, style, performance, and maintainability.

    Produces structured output with severity-tagged comments and an
    overall approval decision.
    """

    def __init__(
        self,
        llm_provider: LLMProvider,
        tool_registry: ToolRegistry,
        rag_retriever: RAGRetriever,
        model_preference: str = "cloud",
        max_tool_iterations: int | None = None,
    ) -> None:
        super().__init__(
            AgentType.REVIEW,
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
            "You are a senior code reviewer. The code to review is provided "
            "directly in the task description under '## Code Under Review'. "
            "Read it carefully from there — do NOT call any tools.\n\n"
            "Review the provided code and output ONLY a JSON object:\n"
            "```json\n"
            "{\n"
            '  "approved": true/false,\n'
            '  "summary": "Overall assessment in 1-3 sentences",\n'
            '  "comments": [\n'
            "    {\n"
            '      "severity": "BLOCKER|MAJOR|MINOR|NIT",\n'
            '      "file": "filename.py",\n'
            '      "line": 0,\n'
            '      "message": "Issue description",\n'
            '      "suggestion": "How to fix"\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "```\n\n"
            "Severity rules — be VERY conservative:\n"
            "- BLOCKER: ONLY if you can point to a specific line with a literal bug "
            "(wrong return value, crash, data corruption). If tests pass, there are "
            "NO BLOCKERs — do not invent them.\n"
            "- MAJOR: Real performance problems you can see in the code.\n"
            "- MINOR: Style, naming, documentation improvements.\n"
            "- NIT: Cosmetic preferences.\n\n"
            "Approval must be based on the supplied changed files and requested behavior. "
            "Do not assume tests passed unless deterministic evidence is provided.\n"
            "Output ONLY the JSON object — no other text."
        )

    @property
    def available_tools(self) -> list[str]:
        return []

    # ------------------------------------------------------------------
    # Output parsing
    # ------------------------------------------------------------------

    def _parse_output(self, content: str) -> dict[str, Any]:
        """Parse the review agent's JSON output into a structured dict.

        Falls back gracefully if the LLM produces malformed JSON.
        """
        parsed = self._extract_json(content)

        if (
            parsed is None
            or not isinstance(parsed.get("approved"), bool)
            or not isinstance(parsed.get("summary"), str)
            or not isinstance(parsed.get("comments"), list)
        ):
            return {
                "type": "review_result",
                "approved": False,
                "summary": "Review output could not be parsed; approval is unknown.",
                "comments": [{
                    "severity": "BLOCKER",
                    "file": "",
                    "line": 0,
                    "comment": "Review produced no valid structured decision.",
                    "suggestion": "Retry the review or stop with an unverified result.",
                }],
                "raw_output": content,
                "agent": self.agent_type.value,
                "total_cost_usd": self.total_cost,
            }

        comments = self._build_comments(parsed.get("comments", []))
        if len(comments) != len(parsed["comments"]):
            return {
                "type": "review_result",
                "approved": False,
                "summary": "Review comments did not match the required schema.",
                "comments": [{"severity": "BLOCKER", "file": "", "line": 0, "comment": "Review produced invalid structured comments.", "suggestion": "Retry review."}],
                "raw_output": content,
                "agent": self.agent_type.value,
                "total_cost_usd": self.total_cost,
            }
        has_blockers = any(c.severity == Severity.BLOCKER for c in comments)

        approved = parsed["approved"]
        if has_blockers:
            approved = False

        return {
            "type": "review_result",
            "approved": approved,
            "summary": parsed.get("summary", ""),
            "comments": [self._comment_to_dict(c) for c in comments],
            "raw_output": content,
            "agent": self.agent_type.value,
            "total_cost_usd": self.total_cost,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any] | None:
        """Try to pull a JSON object out of the LLM response.

        Handles cases where the model wraps JSON in markdown fences or
        includes preamble text before the object.
        """
        # Try the whole string first
        try:
            return json.loads(text)
        except (json.JSONDecodeError, TypeError):
            pass

        # Strip markdown code fences
        fenced = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
        if fenced:
            try:
                return json.loads(fenced.group(1))
            except (json.JSONDecodeError, TypeError):
                pass

        # Find the first { ... } block
        brace_match = re.search(r"\{.*\}", text, re.DOTALL)
        if brace_match:
            try:
                return json.loads(brace_match.group(0))
            except (json.JSONDecodeError, TypeError):
                pass

        return None

    @staticmethod
    def _severity_from_str(value: str) -> Severity:
        """Map a severity string to the Severity enum, defaulting to MINOR."""
        mapping = {
            "BLOCKER": Severity.BLOCKER,
            "MAJOR": Severity.MAJOR,
            "MINOR": Severity.MINOR,
            "NIT": Severity.NIT,
        }
        return mapping.get(value.upper().strip(), Severity.MINOR)

    @classmethod
    def _build_comments(
        cls, raw_comments: list[dict[str, Any]]
    ) -> list[ReviewComment]:
        """Convert raw dicts into ReviewComment model instances."""
        comments: list[ReviewComment] = []
        for raw in raw_comments:
            try:
                # Support both field name conventions from different LLMs
                comment = ReviewComment(
                    severity=cls._severity_from_str(raw.get("severity", "MINOR")),
                    file_path=raw.get("file_path") or raw.get("file", "unknown"),
                    line_number=raw.get("line_number") or raw.get("line"),
                    comment=raw.get("comment") or raw.get("message", ""),
                    suggestion=raw.get("suggestion"),
                )
                comments.append(comment)
            except Exception:
                continue
        return comments

    @staticmethod
    def _comment_to_dict(comment: ReviewComment) -> dict[str, Any]:
        """Serialise a ReviewComment to a plain dict for the API layer."""
        return {
            "severity": comment.severity.value if hasattr(comment.severity, "value") else str(comment.severity),
            "file_path": comment.file_path,
            "line_number": comment.line_number,
            "comment": comment.comment,
            "suggestion": comment.suggestion,
        }
