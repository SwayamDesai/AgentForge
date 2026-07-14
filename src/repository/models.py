"""Typed repository and worktree contracts."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class RepositoryInfo(BaseModel):
    """Canonical information captured when a user selects a repository."""

    repository_id: str = Field(min_length=16, max_length=64)
    name: str = Field(min_length=1)
    path: Path
    git_common_dir: Path
    branch: str | None
    head_commit: str = Field(min_length=40, max_length=40)
    dirty: bool
    changes: list[str] = Field(default_factory=list)


class WorktreeInfo(BaseModel):
    """Isolated execution location created from a repository revision."""

    repository: RepositoryInfo
    task_id: str = Field(min_length=1)
    path: Path
    workspace_prefix: str = Field(min_length=1)
    base_revision: str = Field(min_length=40, max_length=40)
