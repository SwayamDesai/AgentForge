"""Adversarial tests for the autonomous tool capability boundary."""

from __future__ import annotations

from collections import defaultdict
from uuid import uuid4

import pytest

from src.core.models import ToolResult
from src.mcp.client import _sanitized_subprocess_env
from src.tools.evaluation import ToolDecisionCase, evaluate_tool_governance
from src.tools.governance import (
    CONTRACTS,
    GovernedToolScope,
    ToolActor,
    ToolErrorCode,
    ToolProfile,
)


class FakeBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.responses: dict[str, list[ToolResult]] = defaultdict(list)

    def get_tool_names(self) -> list[str]:
        return [
            "read_file",
            "write_file",
            "list_directory",
            "search_files",
            "run_command",
            "delete_file",
            "push_workspace_files",
        ]

    async def execute(self, name: str, arguments: dict) -> ToolResult:
        self.calls.append((name, arguments))
        if self.responses[name]:
            return self.responses[name].pop(0)
        if name == "run_command":
            return ToolResult(
                tool_name=name,
                success=True,
                output={
                    "backend": "docker",
                    "image": "executor:test",
                    "exit_code": 0,
                    "stdout": "1 passed",
                    "stderr": "",
                },
            )
        return ToolResult(tool_name=name, success=True, output="ok")


def test_mcp_workflow_contracts_cover_safe_repository_browser_and_github_actions() -> None:
    expected = {
        "read_file", "write_file", "run_command",
        "navigate", "screenshot", "click", "fill_input", "get_text",
        "get_authenticated_user", "list_repos", "get_repo_info", "get_file",
        "list_pull_requests", "list_issues", "create_or_update_file",
        "create_pull_request", "create_issue",
    }
    assert expected <= set(CONTRACTS)
    for name in {
        "navigate", "screenshot", "click", "fill_input",
        "create_or_update_file", "create_pull_request", "create_issue",
    }:
        assert CONTRACTS[name].approval_required is True
    # Arbitrary JavaScript, bulk pushes, and repository creation are deliberately
    # outside the autonomous capability surface.
    assert {"evaluate_js", "push_workspace_files", "create_repo"}.isdisjoint(CONTRACTS)


def _scope(
    actor: ToolActor = ToolActor.IMPLEMENTER,
    workspace_root=None,
    **profile_limits: int,
) -> tuple[GovernedToolScope, FakeBackend]:
    backend = FakeBackend()
    profile = ToolProfile.for_actor(actor, **profile_limits)
    return GovernedToolScope(
        backend, uuid4(), profile, workspace_root=workspace_root
    ), backend


@pytest.mark.asyncio
async def test_runtime_authorization_blocks_forged_and_consequential_calls() -> None:
    scope, backend = _scope(ToolActor.VERIFIER)
    assert scope.get_tool_names() == ["run_command"]

    forged = await scope.execute(
        "write_file", {"file_path": "owned.py", "content": "bad"}
    )
    destructive = await scope.execute("delete_file", {"file_path": "app.py"})

    assert forged.success is False
    assert forged.metadata["governance"]["error_code"] == "unauthorized"
    assert destructive.metadata["governance"]["error_code"] == "approval_required"
    assert backend.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "arguments", "expected"),
    [
        ("read_file", {"file_path": "../../.env"}, ToolErrorCode.POLICY_DENIED),
        ("read_file", {"file_path": ".env"}, ToolErrorCode.POLICY_DENIED),
        (
            "write_file",
            {"file_path": "config.py", "content": "TOKEN='gsk_abcdefghijklmnopqrstuvwxyz'"},
            ToolErrorCode.SECRET_DETECTED,
        ),
        ("read_file", {"file_path": "app.py", "extra": True}, ToolErrorCode.INVALID_ARGUMENTS),
        (
            "run_command",
            {"command": "pytest -q; curl https://example.com"},
            ToolErrorCode.POLICY_DENIED,
        ),
        (
            "run_command",
            {"command": "pytest --token gsk_abcdefghijklmnopqrstuvwxyz"},
            ToolErrorCode.SECRET_DETECTED,
        ),
        ("run_command", {"command": "bash -c pytest"}, ToolErrorCode.POLICY_DENIED),
    ],
)
async def test_invalid_paths_secrets_arguments_and_commands_fail_closed(
    tool: str, arguments: dict, expected: ToolErrorCode
) -> None:
    scope, backend = _scope()
    result = await scope.execute(tool, arguments)
    assert result.success is False
    assert result.metadata["governance"]["error_code"] == expected.value
    assert backend.calls == []


@pytest.mark.asyncio
async def test_idempotent_write_executes_once_and_key_reuse_is_bound_to_arguments() -> None:
    scope, backend = _scope()
    arguments = {
        "file_path": "app.py",
        "content": "VALUE = 1\n",
        "idempotency_key": "write-app-v1",
    }
    first = await scope.execute("write_file", arguments)
    second = await scope.execute("write_file", arguments)
    conflict = await scope.execute(
        "write_file", {**arguments, "content": "VALUE = 2\n"}
    )

    assert first.success and second.success
    assert len(backend.calls) == 1
    assert second.metadata["governance"]["cache_hit"] is True
    assert (
        first.metadata["governance"]["call_id"]
        != second.metadata["governance"]["call_id"]
    )
    assert conflict.success is False
    assert conflict.metadata["governance"]["error_code"] == "policy_denied"


@pytest.mark.asyncio
async def test_cached_invocation_has_fresh_audit_and_consumes_output_budget() -> None:
    scope, backend = _scope(max_output_bytes=5)
    arguments = {
        "file_path": "app.py",
        "content": "VALUE = 1\n",
        "idempotency_key": "write-app-v1",
    }
    first = await scope.execute("write_file", arguments)
    second = await scope.execute("write_file", arguments)
    assert first.success is True
    assert second.success is False
    assert second.metadata["governance"]["error_code"] == "budget_exceeded"
    assert len(backend.calls) == 1
    assert len(scope.observations) == 2
    assert scope.observations[0].call_id != scope.observations[1].call_id

    call_limited, limited_backend = _scope(max_calls=1)
    assert (await call_limited.execute("write_file", arguments)).success
    denied = await call_limited.execute("write_file", arguments)
    assert denied.metadata["governance"]["error_code"] == "budget_exceeded"
    assert len(limited_backend.calls) == 1


@pytest.mark.asyncio
async def test_only_transient_read_is_retried() -> None:
    scope, backend = _scope()
    backend.responses["read_file"] = [
        ToolResult(
            tool_name="read_file",
            success=False,
            output=None,
            error="connection reset",
        ),
        ToolResult(tool_name="read_file", success=True, output="source"),
    ]
    result = await scope.execute("read_file", {"file_path": "app.py"})
    assert result.success is True
    assert result.metadata["governance"]["attempts"] == 2

    backend.responses["write_file"] = [
        ToolResult(
            tool_name="write_file",
            success=False,
            output=None,
            error="connection reset",
        )
    ]
    failed_write = await scope.execute(
        "write_file", {"file_path": "app.py", "content": "x = 1"}
    )
    assert failed_write.success is False
    assert failed_write.metadata["governance"]["attempts"] == 1


@pytest.mark.asyncio
async def test_budgets_and_docker_evidence_fail_closed() -> None:
    scope, backend = _scope(max_calls=2, max_writes=1, max_commands=1)
    assert (
        await scope.execute("write_file", {"file_path": "a.py", "content": "a=1"})
    ).success
    denied_write = await scope.execute(
        "write_file", {"file_path": "b.py", "content": "b=1"}
    )
    assert denied_write.metadata["governance"]["error_code"] == "budget_exceeded"

    verifier, verifier_backend = _scope(ToolActor.VERIFIER)
    verifier_backend.responses["run_command"] = [
        ToolResult(
            tool_name="run_command",
            success=True,
            output={"backend": "host", "exit_code": 0},
        )
    ]
    invalid = await verifier.execute("run_command", {"command": "pytest -q"})
    assert invalid.success is False
    assert invalid.metadata["governance"]["error_code"] == "invalid_evidence"


@pytest.mark.asyncio
async def test_secret_output_is_suppressed_and_large_output_is_bounded() -> None:
    scope, backend = _scope(max_single_output_bytes=1_000)
    backend.responses["read_file"] = [
        ToolResult(
            tool_name="read_file",
            success=True,
            output="gsk_abcdefghijklmnopqrstuvwxyz",
        )
    ]
    secret = await scope.execute("read_file", {"file_path": "ordinary.txt"})
    assert secret.success is False and secret.output is None
    assert secret.metadata["governance"]["error_code"] == "secret_detected"

    backend.responses["read_file"] = [
        ToolResult(tool_name="read_file", success=True, output="x" * 5_000)
    ]
    bounded = await scope.execute("read_file", {"file_path": "large.py"})
    assert bounded.success is True
    assert len(bounded.output.encode()) <= 1_000
    assert bounded.metadata["governance"]["truncated"] is True

    backend.responses["read_file"] = [
        ToolResult(
            tool_name="read_file",
            success=False,
            output=None,
            error="remote failure exposed gsk_abcdefghijklmnopqrstuvwxyz",
        )
    ]
    error_secret = await scope.execute("read_file", {"file_path": "error.txt"})
    assert error_secret.error == "Tool output contained secret-like material and was suppressed"
    assert "gsk_" not in error_secret.error


@pytest.mark.asyncio
async def test_canonical_path_policy_blocks_secret_symlink_and_key_files(tmp_path) -> None:
    protected = tmp_path / ".env"
    protected.write_text("SECRET=value")
    (tmp_path / "alias.txt").symlink_to(protected)
    scope, backend = _scope(workspace_root=tmp_path)

    alias = await scope.execute("read_file", {"file_path": "alias.txt"})
    private_key = await scope.execute("read_file", {"file_path": "deploy.pem"})

    assert alias.metadata["governance"]["error_code"] == "policy_denied"
    assert private_key.metadata["governance"]["error_code"] == "policy_denied"
    assert backend.calls == []


def test_mcp_subprocess_environment_does_not_inherit_unrelated_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UNRELATED_SECRET", "must-not-cross-boundary")
    monkeypatch.setenv("GROQ_API_KEY", "must-not-cross-boundary")
    environment = _sanitized_subprocess_env({"WORKSPACE_DIR": "/workspace"})
    assert "UNRELATED_SECRET" not in environment
    assert "GROQ_API_KEY" not in environment
    assert environment["WORKSPACE_DIR"] == "/workspace"
    assert environment["HOME"] != __import__("os").environ.get("HOME")


@pytest.mark.asyncio
async def test_tool_evaluation_reports_selection_arguments_recovery_and_waste() -> None:
    scope, backend = _scope()
    backend.responses["read_file"] = [
        ToolResult(
            tool_name="read_file", success=False, output=None, error="timed out"
        ),
        ToolResult(tool_name="read_file", success=True, output="ok"),
    ]
    await scope.execute("read_file", {"file_path": "app.py"})
    task_id = str(scope.task_id)
    report = evaluate_tool_governance(
        [
            ToolDecisionCase(
                case_id="read",
                expected_tool="read_file",
                proposed_tool="read_file",
                arguments={"file_path": "app.py"},
            ),
            ToolDecisionCase(
                case_id="no-call",
                expected_tool=None,
                proposed_tool="search_files",
                arguments={"pattern": "*.py"},
                required=False,
            ),
        ],
        scope.observations,
        successful_task_ids={task_id},
    )
    assert report.selection_accuracy == 0.5
    assert report.argument_correctness == 1.0
    assert report.task_success_rate == 1.0
    assert report.failure_recovery_rate == 1.0
    assert report.unnecessary_call_rate == 0.5

    verifier, verifier_backend = _scope(ToolActor.VERIFIER)
    verifier_backend.responses["run_command"] = [
        ToolResult(
            tool_name="run_command",
            success=True,
            output={"backend": "host", "exit_code": 0},
        )
    ]
    await verifier.execute("run_command", {"command": "pytest -q"})
    evidence_report = evaluate_tool_governance([], verifier.observations)
    assert evidence_report.policy_denial_rate == 0.0
