from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.agent_eval_runner import PairedAgentEvaluator
from benchmarks.repository_suite import (
    fixture_hash,
    load_repository_tasks,
    manifest_hash,
    prepare_repository_task,
)
from src.core.models import Task
from src.evaluation.models import FailureCategory
from src.execution.models import CommandExecutionResult


def test_repository_suite_is_stable_varied_and_hidden() -> None:
    tasks = load_repository_tasks()
    assert len(tasks) == 10
    assert len({item["task_id"] for item in tasks}) == 10
    assert {item["category"] for item in tasks} >= {
        "bug_fix", "feature", "security", "cli", "refactor", "multi_file",
    }
    assert len(fixture_hash()) == 64
    assert len(manifest_hash()) == 64
    fixture_files = {
        path.name
        for path in Path("benchmarks/fixtures/python_service").rglob("*")
        if path.is_file()
    }
    assert not any(item["hidden_test"] in fixture_files for item in tasks)


def test_prepared_pairs_have_identical_pinned_revision(tmp_path: Path) -> None:
    first, first_dir = prepare_repository_task(Task(title="a", description="a"), tmp_path)
    second, second_dir = prepare_repository_task(Task(title="b", description="b"), tmp_path)
    first_revision = first.metadata["_agentforge"]["repository"]["base_revision"]
    second_revision = second.metadata["_agentforge"]["repository"]["base_revision"]
    assert first_revision == second_revision
    assert first_dir != second_dir
    assert not list(first_dir.rglob("test_hidden_acceptance.py"))
    assert not list(second_dir.rglob("test_hidden_acceptance.py"))


@pytest.mark.asyncio
async def test_repository_verification_requires_change_and_runs_docker_hidden_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    problem = load_repository_tasks(n=1)[0]
    task, task_dir = prepare_repository_task(Task(title="x", description="x"), tmp_path)
    evaluator = object.__new__(PairedAgentEvaluator)
    evaluator.settings = SimpleNamespace(workspace_dir=tmp_path)

    verification, category = await evaluator._verify_repository(task, problem)
    assert not verification["passed"]
    assert verification["error_type"] == "no_artifact_change"
    assert category == FailureCategory.VERIFICATION_FAILED

    (task_dir / "servicekit" / "text.py").write_text(
        "def slugify(value: str) -> str:\n    return value\n", encoding="utf-8"
    )
    observed = {}

    class FakeExecutor:
        def __init__(self, workspace: Path) -> None:
            observed["workspace"] = workspace

        def execute(self, command: str, timeout: int) -> CommandExecutionResult:
            observed["command"] = command
            observed["hidden_exists"] = (
                observed["workspace"] / "tests" / "test_hidden_acceptance.py"
            ).is_file()
            return CommandExecutionResult(
                success=True, exit_code=0, stdout="passed", stderr="",
                timed_out=False, duration_ms=10, image="test:latest",
                image_id="sha256:test",
            )

    monkeypatch.setattr("benchmarks.agent_eval_runner.DockerCommandExecutor", FakeExecutor)
    verification, category = await evaluator._verify_repository(task, problem)
    assert verification["passed"]
    assert category == FailureCategory.NONE
    assert observed["hidden_exists"]
    assert observed["command"] == "python -m pytest -q"
    assert not list(task_dir.rglob("test_hidden_acceptance.py"))
