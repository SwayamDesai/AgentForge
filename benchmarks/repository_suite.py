"""Versioned, dependency-light Python repository evaluation fixtures."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from src.core.models import Task


ROOT = Path(__file__).resolve().parent
FIXTURE_ROOT = ROOT / "fixtures" / "python_service"
TASK_ROOT = ROOT / "repository_tasks"
MANIFEST_PATH = TASK_ROOT / "tasks.json"


def load_repository_tasks(n: int = 10, offset: int = 0) -> list[dict[str, Any]]:
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    selected = raw[offset:offset + n]
    for item in selected:
        item["benchmark_type"] = "repository"
        item["test_command"] = "python -m pytest -q"
        item["timeout_seconds"] = 60
        item["fixture_hash"] = fixture_hash()
    return selected


def fixture_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(
        item for item in FIXTURE_ROOT.rglob("*")
        if item.is_file() and not _generated_path(item.relative_to(FIXTURE_ROOT))
    ):
        digest.update(path.relative_to(FIXTURE_ROOT).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def manifest_hash() -> str:
    return hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()


def prepare_repository_task(task: Task, workspace_root: Path) -> tuple[Task, Path]:
    """Create a fresh, committed byte-identical repository for one trial."""
    task_dir = workspace_root.expanduser().resolve() / str(task.task_id)
    if task_dir.exists():
        raise FileExistsError(f"Evaluation workspace already exists: {task_dir}")
    shutil.copytree(
        FIXTURE_ROOT, task_dir,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", ".venv"),
    )
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "AgentForge Evaluation",
        "GIT_AUTHOR_EMAIL": "evaluation@localhost",
        "GIT_COMMITTER_NAME": "AgentForge Evaluation",
        "GIT_COMMITTER_EMAIL": "evaluation@localhost",
        "GIT_AUTHOR_DATE": "2000-01-01T00:00:00Z",
        "GIT_COMMITTER_DATE": "2000-01-01T00:00:00Z",
    }
    for argv in (
        ["git", "init", "-q"],
        ["git", "add", "."],
        ["git", "commit", "-q", "-m", "Pinned evaluation fixture"],
    ):
        subprocess.run(argv, cwd=task_dir, env=env, check=True, capture_output=True)
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=task_dir, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    repository_id = hashlib.sha256(f"repository-eval:{fixture_hash()}".encode()).hexdigest()
    existing_context = task.metadata.get("_agentforge", {})
    prepared = task.model_copy(update={
        "metadata": {
            **task.metadata,
            "_agentforge": {
                **existing_context,
                "workspace_mode": "repository",
                "workspace_prefix": str(task.task_id),
                "repository": {
                    "repository_id": repository_id,
                    "base_revision": revision,
                },
            },
        },
    })
    return prepared, task_dir


def hidden_test_path(problem: dict[str, Any]) -> Path:
    path = (TASK_ROOT / "hidden" / str(problem["hidden_test"])).resolve()
    path.relative_to((TASK_ROOT / "hidden").resolve())
    if not path.is_file():
        raise FileNotFoundError(f"Hidden test is missing: {path.name}")
    return path


def _generated_path(path: Path) -> bool:
    return bool(
        {"__pycache__", ".pytest_cache", ".venv"} & set(path.parts)
        or path.suffix in {".pyc", ".pyo"}
    )
