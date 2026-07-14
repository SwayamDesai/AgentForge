"""Safe local Git repository discovery and isolated worktree creation.

Git is invoked with an argument vector and ``shell=False``.  User-selected
paths are canonicalized and constrained to configured repository roots before
any Git operation is attempted.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import subprocess
from pathlib import Path
from uuid import UUID

import structlog

from src.core.config import Settings
from src.repository.models import RepositoryInfo, WorktreeInfo

logger = structlog.get_logger(__name__)

_DISCOVERY_SKIP_DIRS = frozenset(
    {
        ".cache",
        ".tox",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "vendor",
        "venv",
    }
)
_GIT_TIMEOUT_SECONDS = 30


class RepositoryError(ValueError):
    """A repository selection or worktree operation is invalid."""


class RepositoryConflictError(RepositoryError):
    """The repository changed after the task captured its base revision."""


class RepositoryService:
    """Discover allowed repositories and provision per-task Git worktrees."""

    def __init__(self, settings: Settings) -> None:
        self.workspace_root = settings.workspace_dir.expanduser().resolve()
        self.allowed_roots = settings.resolved_repository_roots
        self.max_depth = settings.repository_discovery_max_depth
        self.worktrees_root = self.workspace_root / "worktrees"
        self._repository_locks: dict[str, asyncio.Lock] = {}

    async def discover(self) -> list[RepositoryInfo]:
        """Return valid Git repositories under configured roots."""
        paths = await asyncio.to_thread(self._discover_paths)
        repositories: list[RepositoryInfo] = []
        for path in paths:
            try:
                repositories.append(await self.validate(path))
            except RepositoryError as exc:
                logger.warning(
                    "repository_discovery_skip", path=str(path), error=str(exc)
                )
        return sorted(
            repositories, key=lambda item: (item.name.lower(), str(item.path))
        )

    async def validate(self, selected_path: str | Path) -> RepositoryInfo:
        """Validate a selected folder and return canonical Git metadata."""
        return await asyncio.to_thread(self._validate_sync, selected_path)

    async def get(self, repository_id: str) -> RepositoryInfo:
        """Resolve an opaque repository ID within the configured roots."""
        repositories = await self.discover()
        for repository in repositories:
            if repository.repository_id == repository_id:
                return repository
        raise RepositoryError(
            f"Repository is not configured or no longer available: {repository_id}"
        )

    async def create_worktree(
        self,
        repository_id: str,
        task_id: UUID | str,
        expected_revision: str,
    ) -> WorktreeInfo:
        """Create an exact-revision detached worktree for *task_id*."""
        repository = await self.get(repository_id)
        if repository.head_commit != expected_revision:
            raise RepositoryConflictError(
                "Repository HEAD changed after task creation; refresh the project selection"
            )
        lock = self._repository_locks.setdefault(
            repository.repository_id, asyncio.Lock()
        )
        async with lock:
            return await asyncio.to_thread(
                self._create_worktree_sync,
                repository,
                str(task_id),
                expected_revision,
            )

    async def remove_worktree(self, worktree: WorktreeInfo) -> None:
        """Remove a temporary worktree and its Git registration idempotently."""
        lock = self._repository_locks.setdefault(
            worktree.repository.repository_id, asyncio.Lock()
        )
        async with lock:
            await asyncio.to_thread(self._remove_worktree_sync, worktree)

    def _remove_worktree_sync(self, worktree: WorktreeInfo) -> None:
        path = worktree.path.resolve()
        path.relative_to(self.worktrees_root.resolve())
        if path.exists():
            self._git(
                worktree.repository.path, "worktree", "remove", "--force", str(path)
            )
        else:
            self._git_optional(worktree.repository.path, "worktree", "prune")

    def _discover_paths(self) -> list[Path]:
        discovered: set[Path] = set()
        for allowed_root in self.allowed_roots:
            if not allowed_root.is_dir():
                continue

            for current, directories, _files in os.walk(
                allowed_root, followlinks=False
            ):
                current_path = Path(current)
                depth = len(current_path.relative_to(allowed_root).parts)
                directories[:] = [
                    name
                    for name in directories
                    if name not in _DISCOVERY_SKIP_DIRS and not name.startswith(".")
                ]

                git_marker = current_path / ".git"
                if git_marker.exists():
                    discovered.add(current_path.resolve())
                    directories[:] = []
                    continue

                if depth >= self.max_depth:
                    directories[:] = []

        return sorted(discovered)

    def _validate_sync(self, selected_path: str | Path) -> RepositoryInfo:
        selected = Path(selected_path).expanduser().resolve()
        if not selected.is_dir():
            raise RepositoryError(f"Selected folder does not exist: {selected}")
        self._require_allowed(selected)

        root_text = self._git(selected, "rev-parse", "--show-toplevel")
        repository_root = Path(root_text).resolve()
        self._require_allowed(repository_root)
        if selected != repository_root:
            raise RepositoryError(
                f"Select the repository root instead of a nested folder: {repository_root}"
            )

        if self._git(repository_root, "rev-parse", "--is-bare-repository") == "true":
            raise RepositoryError("Bare repositories cannot be selected")

        head_commit = self._git(repository_root, "rev-parse", "HEAD")
        branch = self._git_optional(
            repository_root, "symbolic-ref", "--short", "-q", "HEAD"
        )
        common_dir_text = self._git(repository_root, "rev-parse", "--git-common-dir")
        git_common_dir = Path(common_dir_text)
        if not git_common_dir.is_absolute():
            git_common_dir = (repository_root / git_common_dir).resolve()
        else:
            git_common_dir = git_common_dir.resolve()

        status = self._git(
            repository_root,
            "status",
            "--porcelain=v2",
            "-z",
            "--untracked-files=normal",
        )
        changes = [record for record in status.split("\0") if record]
        repository_id = hashlib.sha256(
            str(repository_root).encode("utf-8")
        ).hexdigest()[:24]

        return RepositoryInfo(
            repository_id=repository_id,
            name=repository_root.name,
            path=repository_root,
            git_common_dir=git_common_dir,
            branch=branch or None,
            head_commit=head_commit,
            dirty=bool(changes),
            changes=changes,
        )

    def _create_worktree_sync(
        self,
        repository: RepositoryInfo,
        task_id: str,
        expected_revision: str,
    ) -> WorktreeInfo:
        safe_task_id = self._safe_task_id(task_id)
        destination = (self.worktrees_root / safe_task_id).resolve()
        destination.relative_to(self.workspace_root)
        workspace_prefix = destination.relative_to(self.workspace_root).as_posix()

        if destination.exists():
            existing_head = self._git_optional(destination, "rev-parse", "HEAD")
            if existing_head == expected_revision:
                return WorktreeInfo(
                    repository=repository,
                    task_id=safe_task_id,
                    path=destination,
                    workspace_prefix=workspace_prefix,
                    base_revision=expected_revision,
                )
            raise RepositoryConflictError(
                f"Worktree destination already exists: {destination}"
            )

        self.worktrees_root.mkdir(parents=True, exist_ok=True)
        try:
            self._git(
                repository.path,
                "worktree",
                "add",
                "--detach",
                str(destination),
                expected_revision,
            )
        except Exception:
            if destination.exists() and not any(destination.iterdir()):
                destination.rmdir()
            raise

        logger.info(
            "repository_worktree_created",
            repository_id=repository.repository_id,
            task_id=safe_task_id,
            base_revision=expected_revision,
        )
        return WorktreeInfo(
            repository=repository,
            task_id=safe_task_id,
            path=destination,
            workspace_prefix=workspace_prefix,
            base_revision=expected_revision,
        )

    def _require_allowed(self, path: Path) -> None:
        for allowed_root in self.allowed_roots:
            try:
                path.relative_to(allowed_root)
                return
            except ValueError:
                continue
        roots = ", ".join(str(root) for root in self.allowed_roots)
        raise RepositoryError(
            f"Selected folder is outside configured repository roots: {roots}"
        )

    @staticmethod
    def _safe_task_id(task_id: str) -> str:
        try:
            return str(UUID(task_id))
        except ValueError as exc:
            raise RepositoryError("Worktree task ID must be a UUID") from exc

    @staticmethod
    def _git(repository: Path, *arguments: str) -> str:
        try:
            result = subprocess.run(
                ["git", "-C", str(repository), *arguments],
                check=False,
                capture_output=True,
                text=True,
                timeout=_GIT_TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RepositoryError(f"Git command could not run: {exc}") from exc
        if result.returncode != 0:
            error = (result.stderr or result.stdout or "unknown Git error").strip()
            raise RepositoryError(error[:500])
        return result.stdout.strip()

    @classmethod
    def _git_optional(cls, repository: Path, *arguments: str) -> str:
        try:
            return cls._git(repository, *arguments)
        except RepositoryError:
            return ""
