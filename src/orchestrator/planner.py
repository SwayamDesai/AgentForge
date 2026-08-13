"""Task planner — uses LLM to decompose a task into a per-agent execution plan."""

from __future__ import annotations

import json
import re
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import structlog
from pydantic import BaseModel, Field

from src.core.config import Settings
from src.core.llm import LLMProvider
from src.core.models import Task
from src.core.model_routing import ModelRole
from src.core.run_models import PlanStep, WorkerType

logger = structlog.get_logger(__name__)

_SYSTEM_PROMPT = """\
You are an engineering lead who decomposes coding tasks into concrete steps for
specialised AI agents.

Available agents:
- coding       — writes the implementation code
- review       — reviews code for correctness, style, and maintainability
- security     — scans for OWASP Top 10 and security anti-patterns
- testing      — verifies the implementation with repository test commands

Given a task, decide WHICH agents are needed and in what order.  Return a JSON
object with this exact schema:

{
  "agents_needed": ["coding", "review", "security", "testing"],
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
- review and security run after coding
- testing runs only after review and security approve
- all four lifecycle roles are required; the runtime topology is fixed and fail-closed
- Output ONLY the JSON object — no surrounding text.
"""


class _PlanStepPayload(BaseModel):
    step: int
    agent: str
    description: str = Field(min_length=1)
    depends_on: list[int] = Field(default_factory=list)


class _PlanPayload(BaseModel):
    agents_needed: list[str]
    steps: list[_PlanStepPayload]
    notes: str = ""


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
            response = await self.llm.generate(
                messages,
                model_preference="local",
                span_name="planning",
                role=ModelRole.PLANNING,
                task_id=str(task.task_id),
                response_model=_PlanPayload,
            )
            plan_data = _extract_json(response.content)
            objectives = _validated_objectives(plan_data)
            if objectives:
                plan = _build_plan(task, objectives)
                logger.info(
                    "plan_created",
                    task_id=str(task.task_id),
                    steps=len(plan),
                    agents=list(objectives),
                )
                return [step.model_dump(mode="json") for step in plan]
        except Exception as exc:
            logger.warning("planner_error", error=str(exc), task_id=str(task.task_id))

        # Fallback: default plan — all agents in standard order
        logger.info("plan_fallback", task_id=str(task.task_id))
        return [step.model_dump(mode="json") for step in _default_plan(task)]


def _default_plan(task: Task) -> list[PlanStep]:
    return _build_plan(
        task,
        {
            "coding": "Implement the requested behavior and its tests",
            "review": "Review the observed changes for correctness and maintainability",
            "security": "Review the observed changes for concrete security defects",
            "testing": "Run the repository's deterministic test command in isolation",
        },
    )


def _validated_objectives(plan_data: dict[str, Any] | None) -> dict[str, str] | None:
    if not isinstance(plan_data, dict) or not isinstance(plan_data.get("steps"), list):
        return None
    objectives: dict[str, str] = {}
    for item in plan_data["steps"]:
        if not isinstance(item, dict):
            return None
        agent = item.get("agent")
        description = item.get("description")
        if agent in {"coding", "review", "security", "testing"} and isinstance(
            description, str
        ) and description.strip():
            objectives[agent] = description.strip()
    return objectives if set(objectives) == {"coding", "review", "security", "testing"} else None


def _build_plan(task: Task, objectives: dict[str, str]) -> list[PlanStep]:
    def identity(name: str):
        return uuid5(NAMESPACE_URL, f"{task.task_id}:plan:1:{name}")

    spec_id = identity("spec")
    coding_id = identity("coding")
    static_check_id = identity("static_check")
    review_id = identity("review")
    security_id = identity("security")
    return [
        # Authored first so the requested behavior has a deterministic definition
        # before any production code is written.
        PlanStep(
            step_id=spec_id,
            plan_revision=1,
            worker=WorkerType.SPEC,
            objective=(
                "Express the requested behavior as one acceptance test and observe "
                "it failing before any implementation"
            ),
            required_capabilities=["read_file", "write_file", "run_command"],
        ),
        PlanStep(
            step_id=coding_id,
            plan_revision=1,
            worker=WorkerType.IMPLEMENTER,
            objective=objectives["coding"],
            depends_on=[spec_id],
            required_capabilities=["read_file", "write_file", "run_command"],
        ),
        # Deterministic and model-independent, so it is always planned rather
        # than proposed by the model, and it runs before any model review.
        PlanStep(
            step_id=static_check_id,
            plan_revision=1,
            worker=WorkerType.STATIC_CHECKER,
            objective=(
                "Run deterministic syntax and lint checks on the changed files "
                "inside the restricted executor"
            ),
            depends_on=[coding_id],
            required_capabilities=["run_command"],
        ),
        PlanStep(
            step_id=review_id,
            plan_revision=1,
            worker=WorkerType.REVIEWER,
            objective=objectives["review"],
            depends_on=[static_check_id],
        ),
        PlanStep(
            step_id=security_id,
            plan_revision=1,
            worker=WorkerType.SECURITY,
            objective=objectives["security"],
            depends_on=[static_check_id],
        ),
        PlanStep(
            step_id=identity("testing"),
            plan_revision=1,
            worker=WorkerType.VERIFIER,
            objective=objectives["testing"],
            depends_on=[review_id, security_id],
            required_capabilities=["run_command"],
        ),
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
