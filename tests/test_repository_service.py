"""Repository identity, revision pinning, and worktree isolation tests."""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from uuid import uuid4

import pytest

from src.core.config import Settings
from src.repository.service import (
    RepositoryConflictError,
    RepositoryError,
    RepositoryService,
)


def _git(path: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), *args], capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def _repository(path: Path) -> Path:
    path.mkdir(parents=True)
    _git(path, "init")
    _git(path, "config", "user.email", "tests@example.com")
    _git(path, "config", "user.name", "Test User")
    (path / "hello world.txt").write_text("first\n", encoding="utf-8")
    _git(path, "add", ".")
    _git(path, "commit", "-m", "initial")
    return path


def _service(tmp_path: Path, root: Path) -> RepositoryService:
    return RepositoryService(
        Settings(
            _env_file=None,
            repository_roots=[root],
            workspace_dir=tmp_path / "agent-workspace",
            memory_enabled=False,
        )
    )


@pytest.mark.asyncio
async def test_discovery_reports_dirty_unicode_repository(tmp_path: Path) -> None:
    repo = _repository(tmp_path / "allowed" / "demo repo")
    (repo / "héllo.py").write_text("print('changed')\n", encoding="utf-8")
    service = _service(tmp_path, tmp_path / "allowed")

    discovered = await service.discover()

    assert len(discovered) == 1
    assert discovered[0].path == repo.resolve()
    assert discovered[0].dirty is True
    assert len(discovered[0].head_commit) == 40


@pytest.mark.asyncio
async def test_validation_rejects_outside_nested_and_non_git_paths(
    tmp_path: Path,
) -> None:
    allowed = tmp_path / "allowed"
    repo = _repository(allowed / "repo")
    nested = repo / "src"
    nested.mkdir()
    outside = _repository(tmp_path / "outside")
    service = _service(tmp_path, allowed)

    with pytest.raises(RepositoryError, match="outside configured"):
        await service.validate(outside)
    with pytest.raises(RepositoryError, match="repository root"):
        await service.validate(nested)
    with pytest.raises(RepositoryError):
        await service.validate(allowed)


@pytest.mark.asyncio
async def test_worktree_is_detached_and_pinned_to_captured_revision(
    tmp_path: Path,
) -> None:
    repo = _repository(tmp_path / "allowed" / "repo")
    service = _service(tmp_path, tmp_path / "allowed")
    selected = await service.validate(repo)
    task_id = uuid4()

    worktree = await service.create_worktree(
        selected.repository_id, task_id, selected.head_commit
    )

    assert _git(worktree.path, "rev-parse", "HEAD") == selected.head_commit
    assert _git(worktree.path, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
    repeated = await service.create_worktree(
        selected.repository_id, task_id, selected.head_commit
    )
    assert repeated.path == worktree.path

    await service.remove_worktree(worktree)
    assert not worktree.path.exists()
    registered = _git(repo, "worktree", "list", "--porcelain")
    assert str(worktree.path) not in registered


@pytest.mark.asyncio
async def test_head_change_conflicts_and_concurrent_creation_is_idempotent(
    tmp_path: Path,
) -> None:
    repo = _repository(tmp_path / "allowed" / "repo")
    service = _service(tmp_path, tmp_path / "allowed")
    selected = await service.validate(repo)
    task_id = uuid4()
    first, second = await asyncio.gather(
        service.create_worktree(selected.repository_id, task_id, selected.head_commit),
        service.create_worktree(selected.repository_id, task_id, selected.head_commit),
    )
    assert first.path == second.path

    (repo / "next.txt").write_text("next\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "next")
    with pytest.raises(RepositoryConflictError, match="HEAD changed"):
        await service.create_worktree(
            selected.repository_id, uuid4(), selected.head_commit
        )
