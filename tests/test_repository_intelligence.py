"""Deterministic repository-map behavior and evidence tests."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from src.repository.intelligence import RepositoryExplorer


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def _fixture_repository(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "genuine repo ü"
    root.mkdir()
    _git(root, "init")
    _git(root, "config", "user.email", "tests@example.com")
    _git(root, "config", "user.name", "Tests")
    (root / "src").mkdir()
    (root / "tests").mkdir()
    (root / "src" / "main.py").write_text(
        "from fastapi import FastAPI\n\ndef main():\n    return 1\n\nif __name__ == '__main__':\n    main()\n"
    )
    (root / "tests" / "test_main.py").write_text("def test_main():\n    assert True\n")
    (root / "pyproject.toml").write_text(
        '[project]\nname="demo"\ndependencies=["fastapi>=0.100"]\n'
        '[project.optional-dependencies]\ndev=["pytest>=8"]\n'
        '[tool.pytest.ini_options]\naddopts="-q"\n'
    )
    (root / "README.md").write_text("# Demo\n")
    (root / ".env").write_text("SECRET=excluded\n")
    (root / ".env.staging").write_text("SECRET=also-excluded\n")
    (root / ".env.example").write_text("TOKEN=placeholder\n")
    (root / "binary.py").write_bytes(b"abc\0def")
    outside = tmp_path / "outside.py"
    outside.write_text("secret")
    (root / "escape.py").symlink_to(outside)
    _git(root, "add", "-f", ".")
    _git(root, "commit", "-m", "fixture")
    revision = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return root, revision


def test_repository_map_is_deterministic_and_evidence_backed(tmp_path: Path) -> None:
    root, revision = _fixture_repository(tmp_path)
    explorer = RepositoryExplorer()
    first = explorer.explore(root, "repo-1234567890123456", revision)
    second = explorer.explore(root, "repo-1234567890123456", revision)
    assert first.model_dump() == second.model_dump()
    assert first.cache_key == second.cache_key
    language_counts = {item.language: item.files for item in first.languages}
    assert language_counts["python"] == 2
    assert language_counts["markdown"] == 1
    assert any(
        dep.name == "fastapi" and dep.group == "runtime" for dep in first.dependencies
    )
    assert any(
        dep.name == "pytest" and dep.group == "optional" for dep in first.dependencies
    )
    assert any(item.kind == "python-main" for item in first.entry_points)
    assert first.tests.frameworks == ["pytest"]
    assert first.tests.commands == ["pytest -q"]
    assert first.important_files[0].path == "pyproject.toml"
    skipped = {item.path: item.reason for item in first.skipped_files}
    assert skipped[".env"] == "secret-like file"
    assert skipped[".env.staging"] == "secret-like file"
    assert ".env.example" in {item.path for item in first.files}
    assert skipped["binary.py"] == "binary"
    assert skipped["escape.py"] == "symlink escapes repository"


def test_map_identity_changes_with_revision(tmp_path: Path) -> None:
    root, revision = _fixture_repository(tmp_path)
    first = RepositoryExplorer().explore(root, "repo-1234567890123456", revision)
    (root / "src" / "main.py").write_text("print('changed')\n")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "change")
    new_revision = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    second = RepositoryExplorer().explore(root, "repo-1234567890123456", new_revision)
    assert first.cache_key != second.cache_key
    assert first.files != second.files


def test_explorer_rejects_a_mislabeled_worktree_revision(tmp_path: Path) -> None:
    root, _revision = _fixture_repository(tmp_path)
    with pytest.raises(ValueError, match="HEAD does not match"):
        RepositoryExplorer().explore(root, "repo-1234567890123456", "f" * 40)


def test_explorer_rejects_dirty_tracked_content(tmp_path: Path) -> None:
    root, revision = _fixture_repository(tmp_path)
    (root / "src" / "main.py").write_text("print('not committed')\n")
    with pytest.raises(ValueError, match="clean exact-revision"):
        RepositoryExplorer().explore(root, "repo-1234567890123456", revision)


def test_malformed_manifest_is_reported_without_destroying_the_map(
    tmp_path: Path,
) -> None:
    root, _revision = _fixture_repository(tmp_path)
    (root / "package.json").write_text("{not-json")
    _git(root, "add", "package.json")
    _git(root, "commit", "-m", "malformed manifest")
    revision = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    repository_map = RepositoryExplorer().explore(
        root, "repo-1234567890123456", revision
    )
    assert "package.json" in repository_map.manifests
    assert any(
        "Could not parse package.json" in warning for warning in repository_map.warnings
    )
