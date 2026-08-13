"""Security agent — scans generated code for OWASP Top 10 and common vulnerabilities."""

from __future__ import annotations

import json
import re
from typing import Any

from src.core.models import AgentType, SecurityFinding, Severity
from src.core.llm import LLMProvider
from src.tools.registry import ToolRegistry
from src.rag.retriever import RAGRetriever
from src.agents.base import BaseAgent


class SecurityAgent(BaseAgent):
    """Scans code for security vulnerabilities and produces a structured report.

    Uses Ollama locally to save money — security reviews don't need
    cutting-edge quality, just thoroughness.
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
            AgentType.SECURITY,
            llm_provider,
            tool_registry,
            rag_retriever,
            model_preference,
            max_tool_iterations=max_tool_iterations,
        )

    @property
    def system_prompt(self) -> str:
        return (
            "You are a security engineer. The code to scan is provided directly "
            "in the task description under '## Code Under Review'. "
            "Read it from there — do NOT call any tools.\n\n"
            "Scan the provided code for REAL security issues that are actually "
            "present in the code. Only report things you can see, not theoretical "
            "or speculative risks.\n\n"
            "BLOCKER issues (only these):\n"
            "- Hardcoded passwords, API keys, or tokens in the code\n"
            "- SQL queries built by string concatenation with user input\n"
            "- shell=True with user-controlled input\n"
            "- pickle.loads or yaml.load(unsafe) on untrusted data\n"
            "- Unescaped user input written directly to HTML\n\n"
            "Output ONLY this JSON (no other text):\n"
            "```json\n"
            "{\n"
            '  "passed": true/false,\n'
            '  "summary": "One sentence assessment",\n'
            '  "findings": [\n'
            "    {\n"
            '      "finding_type": "HARDCODED_SECRET|SQL_INJECTION|...",\n'
            '      "severity": "BLOCKER|MAJOR|MINOR",\n'
            '      "file_path": "filename.py",\n'
            '      "line_number": 0,\n'
            '      "description": "What is wrong",\n'
            '      "recommendation": "How to fix"\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "```\n"
            "For a simple utility with no networking or user input, "
            "passed=true and findings=[] is the correct output."
        )

    @property
    def available_tools(self) -> list[str]:
        return []

    def _parse_output(self, content: str) -> dict[str, Any]:
        parsed = _extract_json(content)
        if (
            parsed is None
            or not isinstance(parsed.get("passed"), bool)
            or not isinstance(parsed.get("summary"), str)
            or not isinstance(parsed.get("findings"), list)
        ):
            return {
                "type": "security_report",
                "passed": False,
                "summary": "Security report could not be parsed; result is unknown.",
                "findings": [{
                    "finding_type": "UNVERIFIED",
                    "severity": "BLOCKER",
                    "file_path": "",
                    "line_number": 0,
                    "description": "Security review produced no valid structured decision.",
                    "recommendation": "Retry the review or stop with an unverified result.",
                }],
                "raw_output": content,
                "agent": self.agent_type.value,
                "total_cost_usd": self.total_cost,
            }

        findings = _build_findings(parsed.get("findings", []))
        if len(findings) != len(parsed["findings"]):
            return {
                "type": "security_report",
                "passed": False,
                "summary": "Security findings did not match the required schema.",
                "findings": [{"finding_type": "UNVERIFIED", "severity": "BLOCKER", "file_path": "", "line_number": 0, "description": "Security review produced invalid structured findings.", "recommendation": "Retry review."}],
                "raw_output": content,
                "agent": self.agent_type.value,
                "total_cost_usd": self.total_cost,
            }
        has_blockers = any(f.severity == Severity.BLOCKER for f in findings)
        passed = parsed["passed"]
        if has_blockers:
            passed = False

        return {
            "type": "security_report",
            "passed": passed,
            "summary": parsed.get("summary", ""),
            "findings": [_finding_to_dict(f) for f in findings],
            "raw_output": content,
            "agent": self.agent_type.value,
            "total_cost_usd": self.total_cost,
        }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _extract_json(text: str) -> dict[str, Any] | None:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        pass
    fenced = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except (json.JSONDecodeError, TypeError):
            pass
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        try:
            return json.loads(brace.group(0))
        except (json.JSONDecodeError, TypeError):
            pass
    return None


def _severity_from_str(value: str) -> Severity:
    return {
        "BLOCKER": Severity.BLOCKER,
        "MAJOR": Severity.MAJOR,
        "MINOR": Severity.MINOR,
        "NIT": Severity.NIT,
    }.get(value.upper().strip(), Severity.MINOR)


def _build_findings(raw: list[dict[str, Any]]) -> list[SecurityFinding]:
    findings: list[SecurityFinding] = []
    for item in raw:
        try:
            findings.append(SecurityFinding(
                finding_type=item.get("finding_type", "UNKNOWN"),
                severity=_severity_from_str(item.get("severity", "MAJOR")),
                file_path=item.get("file_path", "unknown"),
                line_number=item.get("line_number"),
                description=item.get("description", ""),
                recommendation=item.get("recommendation", ""),
                cvss_score=item.get("cvss_score"),
            ))
        except Exception:
            continue
    return findings


def _finding_to_dict(f: SecurityFinding) -> dict[str, Any]:
    return {
        "finding_type": f.finding_type,
        "severity": f.severity.value,
        "file_path": f.file_path,
        "line_number": f.line_number,
        "description": f.description,
        "recommendation": f.recommendation,
        "cvss_score": f.cvss_score,
    }
