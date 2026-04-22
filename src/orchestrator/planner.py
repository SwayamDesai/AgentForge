"""Task planner — uses LLM to decompose a task into a per-agent execution plan."""

from __future__ import annotations

import json
import re
from typing import Any

import structlog

from src.core.config import Settings
from src.core.llm import LLMProvider
from src.core.models import Task

logger = structlog.get_logger(__name__)

_SYSTEM_PROMPT = """\
You are an engineering lead who decomposes coding tasks into concrete steps for
specialised AI agents.

Available agents:
- coding       — writes the implementation code
- review       — reviews code for correctness, style, and maintainability
- security     — scans for OWASP Top 10 and security anti-patterns
- testing      — generates and runs unit tests
- documentation — produces README and docstrings

Given a task, decide WHICH agents are needed and in what order.  Return a JSON
object with this exact schema:

{
  "agents_needed": ["coding", "review", "security", "testing", "documentation"],
  "steps": [
    {
      "step": 1,
      "agent": "coding",
      "description": "What this agent should do",
      "depends_on": []
    },
    {
      "step": 2,
      "agent": "review",
      "description": "Review the generated code",
      "depends_on": [1]
    }
  ],
  "notes": "Any special instructions or constraints"
}

Rules:
- coding always runs first
- review, security, and testing can run in parallel after coding (depends_on: [1])
- documentation always runs last (depends_on the step numbers of all parallel agents)
- For simple tasks (single utility function) you may skip security/documentation
- Always include testing for non-trivial implementations
- Output ONLY the JSON object — no surrounding text.
"""


class TaskPlanner:
    """Uses the LLM to produce a structured execution plan for a task."""

    def __init__(self, settings: Settings, llm_provider: LLMProvider) -> None:
        self.settings = settings
        self.llm = llm_provider

    async def plan(self, task: Task) -> list[dict[str, Any]]:
        """Return a list of step dicts as defined by the schema above."""
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": f"Task title: {task.title}\n\nTask description:\n{task.description}"},
        ]
        try:
            response = await self.llm.generate(messages, model_preference="local")
            plan_data = _extract_json(response.content)
            if plan_data and "steps" in plan_data:
                logger.info(
                    "plan_created",
                    task_id=str(task.task_id),
                    steps=len(plan_data["steps"]),
                    agents=plan_data.get("agents_needed", []),
                )
                return plan_data["steps"]
        except Exception as exc:
            logger.warning("planner_error", error=str(exc), task_id=str(task.task_id))

        # Fallback: default plan — all agents in standard order
        logger.info("plan_fallback", task_id=str(task.task_id))
        return _default_plan()


def _default_plan() -> list[dict[str, Any]]:
    return [
        {"step": 1, "agent": "coding", "description": "Write the implementation", "depends_on": []},
        {"step": 2, "agent": "review", "description": "Review the code", "depends_on": [1]},
        {"step": 3, "agent": "security", "description": "Security scan", "depends_on": [1]},
        {"step": 4, "agent": "testing", "description": "Write and run tests", "depends_on": [1]},
        {"step": 5, "agent": "documentation", "description": "Generate documentation", "depends_on": [2, 3, 4]},
    ]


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
