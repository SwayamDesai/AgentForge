"""Deterministic execution plan for the fixed lifecycle topology.

The graph's topology is fixed and fail-closed, so a model cannot change which
steps run, in what order, or what gates them.  Asking one to emit a plan anyway
spent a call per run on text that could not affect execution.  What the request
actually needs defined — what "done" means — is defined by the specification
step, as an acceptance test that must fail before the change and pass after it.
"""

from __future__ import annotations

from typing import Any
from uuid import NAMESPACE_URL, uuid5

import structlog

from src.core.config import Settings
from src.core.llm import LLMProvider
from src.core.models import Task
from src.core.run_models import PlanStep, WorkerType

logger = structlog.get_logger(__name__)


class TaskPlanner:
    """Produces the typed plan for the fixed lifecycle.

    Kept as a seam so a future revision can reintroduce model-chosen routing, but
    it performs no inference today: the plan it would return is the only plan the
    graph can execute.
    """

    def __init__(self, settings: Settings, llm_provider: LLMProvider) -> None:
        self.settings = settings
        # Retained so the constructor signature stays stable for callers and for
        # a future revision that reintroduces model-chosen routing.
        self.llm = llm_provider

    async def plan(self, task: Task) -> list[dict[str, Any]]:
        """Return the typed steps for this task's lifecycle."""
        plan = _default_plan(task, self.settings)
        logger.info("plan_created", task_id=str(task.task_id), steps=len(plan))
        return [step.model_dump(mode="json") for step in plan]


def _default_plan(task: Task, settings: Settings) -> list[PlanStep]:
    return _build_plan(
        task,
        settings,
        {
            "coding": "Implement the requested behavior and its tests",
            "review": "Review the observed changes for correctness and maintainability",
            "security": (
                "Scan the changed Python artifacts with a deterministic security "
                "scanner inside the restricted executor"
            ),
            "testing": "Run the repository's deterministic test command in isolation",
        },
    )


def _build_plan(
    task: Task, settings: Settings, objectives: dict[str, str]
) -> list[PlanStep]:
    def identity(name: str):
        return uuid5(NAMESPACE_URL, f"{task.task_id}:plan:1:{name}")

    spec_id = identity("spec")
    coding_id = identity("coding")
    static_check_id = identity("static_check")
    review_id = identity("review")
    security_id = identity("security")
    # The security scan is a configured gate, so it is only planned when it will
    # actually run.  A planned step nothing executes would sit FAILED forever and
    # make the run look stalled at a gate that was switched off.
    security_steps = (
        [
            PlanStep(
                step_id=security_id,
                plan_revision=1,
                worker=WorkerType.SECURITY,
                objective=objectives["security"],
                depends_on=[coding_id],
                required_capabilities=["run_command"],
            )
        ]
        if settings.security_scan_enabled
        else []
    )
    verifier_depends = [review_id, *([security_id] if security_steps else [])]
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
        *security_steps,
        PlanStep(
            step_id=identity("testing"),
            plan_revision=1,
            worker=WorkerType.VERIFIER,
            objective=objectives["testing"],
            depends_on=verifier_depends,
            required_capabilities=["run_command"],
        ),
    ]


