"""Blast radius decides how much process a change pays for.

No human gate: nobody is watching an unattended run, so a change is either
verified by deterministic evidence or it is blocked with a reason.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.core.config import Settings
from src.core.models import Task
from src.orchestrator.graph import (
    Orchestrator,
    _risk_reasons,
    _risk_tier,
)
from src.orchestrator.planner import _default_plan


def _settings(root: Path, **overrides: Any) -> Settings:
    return Settings(
        workspace_dir=root,
        memory_enabled=False,
        max_agent_retries=0,
        spec_enabled=False,
        **overrides,
    )


def _orchestrator(root: Path, **overrides: Any) -> Orchestrator:
    orchestrator = Orchestrator(
        _settings(root, **overrides), MagicMock(), MagicMock(), MagicMock()
    )
    orchestrator.planner.plan = AsyncMock(
        side_effect=lambda task: [
            step.model_dump(mode="json") for step in _default_plan(task, orchestrator.settings)
        ]
    )
    orchestrator.review_agent.run = AsyncMock(
        return_value={"approved": True, "comments": [], "summary": "Approved"}
    )
    return orchestrator


def _container_result(command: str) -> dict[str, Any]:
    return {
        "command": command,
        "success": True,
        "exit_code": 0,
        "timed_out": False,
        "stdout": "1 passed",
        "stderr": "",
        "error": None,
        "passed": 1,
        "failed": 0,
        "errors": 0,
        "backend": "docker",
        "container_id": "container-1",
        "image": "agentforge-executor:py312",
        "image_id": "sha256:test-image",
        "duration_ms": 6,
    }


def _passing_commands(commands: list[str]) -> dict[str, Any]:
    """One shape for both deterministic command groups: checks and security."""
    return {
        "commands": commands,
        "results": [],
        "success": True,
        "exit_code": 0,
        "stdout": "",
        "stderr": "",
        "timed_out": False,
        "error": None,
        "backend": "docker",
        "duration_ms": 2,
        "failed_command": None,
    }


def _stub_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "src.orchestrator.graph._run_tests",
        AsyncMock(side_effect=lambda tools, command, *a, **k: _container_result(command)),
    )
    monkeypatch.setattr(
        "src.orchestrator.graph._run_static_checks",
        AsyncMock(side_effect=lambda tools, commands, timeout: _passing_commands(commands)),
    )


def _writer(paths: dict[str, str]) -> Any:
    async def coding(task: Task, tools: Any = None) -> dict[str, Any]:
        for path, content in paths.items():
            await tools.execute("write_file", {"file_path": path, "content": content})
        return {"summary": "done"}

    return coding


# ── Classification ────────────────────────────────────────────────────────────


def test_a_small_ordinary_change_is_trivial(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    changes = [{"path": "src/util.py", "operation": "modified"}]

    assert _risk_tier(changes, settings) == "trivial"
    assert _risk_reasons(changes, settings) == []


def test_a_larger_change_is_normal(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    changes = [
        {"path": f"src/module_{index}.py", "operation": "modified"}
        for index in range(5)
    ]

    assert _risk_tier(changes, settings) == "normal"


@pytest.mark.parametrize(
    "path",
    [
        "src/auth/session.py",
        "src/core/crypto_helpers.py",
        "migrations/0004_add_column.py",
        ".github/workflows/ci.yml",
        "Dockerfile",
        "pyproject.toml",
    ],
)
def test_a_sensitive_path_is_risky(tmp_path: Path, path: str) -> None:
    settings = _settings(tmp_path)
    changes = [{"path": path, "operation": "modified"}]

    assert _risk_tier(changes, settings) == "risky"
    assert _risk_reasons(changes, settings)


def test_a_deletion_is_risky_whatever_the_path(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    changes = [{"path": "src/util.py", "operation": "deleted"}]

    assert _risk_tier(changes, settings) == "risky"
    assert "was deleted" in _risk_reasons(changes, settings)[0]


def test_a_sprawling_change_is_risky(tmp_path: Path) -> None:
    settings = _settings(tmp_path, risk_review_max_files=3)
    changes = [
        {"path": f"src/module_{index}.py", "operation": "modified"}
        for index in range(4)
    ]

    assert _risk_tier(changes, settings) == "risky"
    assert "above the reviewed maximum" in _risk_reasons(changes, settings)[-1]


def test_tiering_can_be_switched_off_entirely(tmp_path: Path) -> None:
    settings = _settings(tmp_path, risk_tiering_enabled=False)
    changes = [{"path": "src/auth.py", "operation": "deleted"}]

    assert _risk_tier(changes, settings) == "normal"


# ── Routing ───────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_review_is_not_skipped_unless_that_is_opted_into(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skipping review removes a signal, so the default keeps it."""
    orchestrator = _orchestrator(tmp_path)
    orchestrator.coding_agent.run = AsyncMock(side_effect=_writer({"a.py": "A = 1\n"}))
    _stub_gates(monkeypatch)

    result = await orchestrator.run(Task(title="Small", description="add a"))

    assert result["status"] == "completed"
    assert result["final_output"]["risk_tier"] == "trivial"
    orchestrator.review_agent.run.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_trivial_change_can_skip_review_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orchestrator = _orchestrator(tmp_path, risk_skip_review_enabled=True)
    orchestrator.coding_agent.run = AsyncMock(side_effect=_writer({"a.py": "A = 1\n"}))
    _stub_gates(monkeypatch)

    result = await orchestrator.run(Task(title="Small", description="add a"))

    assert result["status"] == "completed"
    orchestrator.review_agent.run.assert_not_awaited()
    output = result["final_output"]
    review_criterion = next(
        item
        for item in output["acceptance_criteria"]
        if "reviewed and findings recorded" in item["description"]
    )
    # Reported as not-run rather than as an approval it never received.
    assert review_criterion["status"] == "unknown"
    assert review_criterion["required"] is False
    evidence = next(item for item in output["evidence"] if item["kind"] == "review")
    assert "classified trivial" in evidence["summary"]


# ── Marker anchoring ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "path",
    [
        "docs/AUTHORS.md",
        "tests/test_tokenizer.py",
        "src/ui/AuthorBadge.tsx",
        "src/authors/list.py",
    ],
)
def test_a_word_that_merely_contains_a_marker_is_not_risky(
    tmp_path: Path, path: str
) -> None:
    """Substring matching would send ordinary files to a human gate."""
    settings = _settings(tmp_path)

    assert _risk_reasons([{"path": path, "operation": "modified"}], settings) == []
    assert _risk_tier([{"path": path, "operation": "modified"}], settings) == "trivial"


@pytest.mark.parametrize(
    "path",
    [
        "src/login/session.py",
        "src/creds/keystore.py",
        "src/credentials.py",
        ".env.production",
        "config/.env",
        "Jenkinsfile",
        ".gitlab-ci.yml",
        "uv.lock",
        "src/jwt_helper.py",
        "app/rbac/policy.py",
        ".github/workflows/release.yml",
    ],
)
def test_consequential_paths_are_risky_even_without_the_obvious_word(
    tmp_path: Path, path: str
) -> None:
    """A false negative here defeats the gate, so these must all be caught."""
    settings = _settings(tmp_path)
    changes = [{"path": path, "operation": "modified"}]

    assert _risk_tier(changes, settings) == "risky", path
    assert _risk_reasons(changes, settings)


