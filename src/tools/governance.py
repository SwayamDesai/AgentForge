"""Runtime authorization and audit boundary for autonomous tool calls."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shlex
from datetime import datetime, timezone
from enum import Enum
from time import monotonic
from typing import Any
from uuid import UUID, NAMESPACE_URL, uuid5
from pathlib import Path

import structlog
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.core.models import ToolResult
from src.approvals.models import ApprovalStatus
from src.approvals.service import ApprovalService

logger = structlog.get_logger(__name__)


class ToolActor(str, Enum):
    IMPLEMENTER = "implementer"
    SPEC = "spec"
    VERIFIER = "verifier"
    SUPERVISOR_READ = "supervisor_read"
    PLANNER = "planner"
    REVIEWER = "reviewer"
    SECURITY = "security"


class ToolEffect(str, Enum):
    READ = "read"
    WRITE = "write"
    EXECUTE = "execute"


class ToolErrorCode(str, Enum):
    UNAUTHORIZED = "unauthorized"
    INVALID_ARGUMENTS = "invalid_arguments"
    POLICY_DENIED = "policy_denied"
    APPROVAL_REQUIRED = "approval_required"
    BUDGET_EXCEEDED = "budget_exceeded"
    TRANSIENT = "transient"
    BACKEND_FAILED = "backend_failed"
    INVALID_EVIDENCE = "invalid_evidence"
    SECRET_DETECTED = "secret_detected"


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")
    idempotency_key: str | None = Field(default=None, min_length=8, max_length=128)


class ReadFileArgs(_Args):
    file_path: str = Field(min_length=1, max_length=1_024)


class WriteFileArgs(ReadFileArgs):
    content: str = Field(max_length=1_000_000)


class ListDirectoryArgs(_Args):
    path: str = Field(default=".", min_length=1, max_length=1_024)
    recursive: bool = False


class SearchFilesArgs(_Args):
    pattern: str = Field(min_length=1, max_length=256)
    path: str = Field(default=".", min_length=1, max_length=1_024)


class SearchCodeArgs(_Args):
    pattern: str = Field(min_length=1, max_length=256)
    path: str = Field(default=".", min_length=1, max_length=1_024)
    file_glob: str = Field(default="*", min_length=1, max_length=256)
    regex: bool = False
    max_results: int = Field(default=50, ge=1, le=200)


class RunCommandArgs(_Args):
    command: str = Field(min_length=1, max_length=4_096)
    timeout: int = Field(default=30, ge=1, le=300)


class DeleteFileArgs(_Args):
    file_path: str = Field(min_length=1, max_length=1_024)


class MoveFileArgs(_Args):
    source: str = Field(min_length=1, max_length=1_024)
    destination: str = Field(min_length=1, max_length=1_024)


class GitHubFileArgs(_Args):
    repo_name: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
    file_path: str = Field(min_length=1, max_length=1_024)
    content: str = Field(max_length=1_000_000)
    commit_message: str = Field(min_length=1, max_length=500)
    branch: str = Field(default="", max_length=255)


class NavigateArgs(_Args):
    url: str = Field(pattern=r"^(?:https://[^\s]+|http://(?:localhost|127\.0\.0\.1)(?::\d+)?(?:/[^\s]*)?)$")


class NoArgs(_Args):
    pass


class ListReposArgs(_Args):
    visibility: str = Field(default="all", pattern=r"^(all|public|private)$")


class RepoArgs(_Args):
    repo_name: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


class GitHubGetFileArgs(RepoArgs):
    file_path: str = Field(min_length=1, max_length=1_024)
    ref: str = Field(default="", max_length=255)


class RepoStateArgs(RepoArgs):
    state: str = Field(default="open", pattern=r"^(open|closed|all)$")


class PullRequestArgs(RepoArgs):
    title: str = Field(min_length=1, max_length=256)
    body: str = Field(default="", max_length=20_000)
    head: str = Field(min_length=1, max_length=255)
    base: str = Field(default="", max_length=255)


class IssueArgs(RepoArgs):
    title: str = Field(min_length=1, max_length=256)
    body: str = Field(default="", max_length=20_000)
    labels: list[str] | None = Field(default=None, max_length=20)


class ScreenshotArgs(_Args):
    output_path: str = Field(default="screenshot.png", min_length=1, max_length=1_024)


class SelectorArgs(_Args):
    selector: str = Field(min_length=1, max_length=1_024)


class FillInputArgs(SelectorArgs):
    value: str = Field(max_length=20_000)


class WaitForSelectorArgs(SelectorArgs):
    timeout_ms: int = Field(default=5_000, ge=1, le=30_000)


class ToolContract(BaseModel):
    name: str
    description: str
    effect: ToolEffect
    arguments_model: type[BaseModel]
    retryable: bool = False
    approval_required: bool = False

    model_config = ConfigDict(arbitrary_types_allowed=True)


CONTRACTS: dict[str, ToolContract] = {
    "read_file": ToolContract(
        name="read_file",
        description="Read one non-secret repository file.",
        effect=ToolEffect.READ,
        arguments_model=ReadFileArgs,
        retryable=True,
    ),
    "list_directory": ToolContract(
        name="list_directory",
        description="List entries within the task repository.",
        effect=ToolEffect.READ,
        arguments_model=ListDirectoryArgs,
        retryable=True,
    ),
    "search_files": ToolContract(
        name="search_files",
        description="Search file names within the task repository.",
        effect=ToolEffect.READ,
        arguments_model=SearchFilesArgs,
        retryable=True,
    ),
    "search_code": ToolContract(
        name="search_code",
        description=(
            "Search file contents within the task repository and return "
            "'path:line: text' matches. Prefer this over reading files one by "
            "one when locating a symbol, error message or call site."
        ),
        effect=ToolEffect.READ,
        arguments_model=SearchCodeArgs,
        retryable=True,
    ),
    "write_file": ToolContract(
        name="write_file",
        description="Write one non-protected repository file.",
        effect=ToolEffect.WRITE,
        arguments_model=WriteFileArgs,
    ),
    "run_command": ToolContract(
        name="run_command",
        description=(
            "Run an allowlisted Python verification command in Docker "
            "(pytest, ruff, mypy, bandit)."
        ),
        effect=ToolEffect.EXECUTE,
        arguments_model=RunCommandArgs,
    ),
    "delete_file": ToolContract(
        name="delete_file", description="Delete one repository path after human approval.",
        effect=ToolEffect.WRITE, arguments_model=DeleteFileArgs, approval_required=True,
    ),
    "move_file": ToolContract(
        name="move_file", description="Move one repository path after human approval.",
        effect=ToolEffect.WRITE, arguments_model=MoveFileArgs, approval_required=True,
    ),
    "create_or_update_file": ToolContract(
        name="create_or_update_file", description="Commit one explicit GitHub file after human approval.",
        effect=ToolEffect.WRITE, arguments_model=GitHubFileArgs, approval_required=True,
    ),
    "navigate": ToolContract(
        name="navigate", description="Navigate to HTTPS or a local development URL after human approval.",
        effect=ToolEffect.EXECUTE, arguments_model=NavigateArgs, approval_required=True,
    ),
    "screenshot": ToolContract(
        name="screenshot", description="Capture the current browser page after human approval.",
        effect=ToolEffect.EXECUTE, arguments_model=ScreenshotArgs, approval_required=True,
    ),
    "click": ToolContract(
        name="click", description="Click a browser element after human approval.",
        effect=ToolEffect.EXECUTE, arguments_model=SelectorArgs, approval_required=True,
    ),
    "fill_input": ToolContract(
        name="fill_input", description="Fill a browser input after human approval.",
        effect=ToolEffect.EXECUTE, arguments_model=FillInputArgs, approval_required=True,
    ),
    "get_text": ToolContract(
        name="get_text", description="Read visible text from the current page.",
        effect=ToolEffect.READ, arguments_model=SelectorArgs,
    ),
    "wait_for_selector": ToolContract(
        name="wait_for_selector", description="Wait for a browser element.",
        effect=ToolEffect.READ, arguments_model=WaitForSelectorArgs,
    ),
    "get_page_title": ToolContract(
        name="get_page_title", description="Read the current page title.",
        effect=ToolEffect.READ, arguments_model=NoArgs,
    ),
    "get_authenticated_user": ToolContract(
        name="get_authenticated_user", description="Read the authenticated GitHub identity.",
        effect=ToolEffect.READ, arguments_model=NoArgs,
    ),
    "list_repos": ToolContract(
        name="list_repos", description="List repositories visible to the authenticated GitHub user.",
        effect=ToolEffect.READ, arguments_model=ListReposArgs,
    ),
    "get_repo_info": ToolContract(
        name="get_repo_info", description="Read GitHub repository metadata.",
        effect=ToolEffect.READ, arguments_model=RepoArgs,
    ),
    "get_file": ToolContract(
        name="get_file", description="Read one file from GitHub.",
        effect=ToolEffect.READ, arguments_model=GitHubGetFileArgs,
    ),
    "list_pull_requests": ToolContract(
        name="list_pull_requests", description="List repository pull requests.",
        effect=ToolEffect.READ, arguments_model=RepoStateArgs,
    ),
    "list_issues": ToolContract(
        name="list_issues", description="List repository issues.",
        effect=ToolEffect.READ, arguments_model=RepoStateArgs,
    ),
    "create_pull_request": ToolContract(
        name="create_pull_request", description="Open a GitHub pull request after human approval.",
        effect=ToolEffect.WRITE, arguments_model=PullRequestArgs, approval_required=True,
    ),
    "create_issue": ToolContract(
        name="create_issue", description="Create a GitHub issue after human approval.",
        effect=ToolEffect.WRITE, arguments_model=IssueArgs, approval_required=True,
    ),
}


_ALLOWED_BY_ACTOR: dict[ToolActor, frozenset[str]] = {
    ToolActor.IMPLEMENTER: frozenset(CONTRACTS),
    # The spec author reads widely, writes only its test, and runs a command
    # solely to observe that the test fails.  No destructive or remote tools.
    ToolActor.SPEC: frozenset(
        {
            "read_file",
            "list_directory",
            "search_files",
            "search_code",
            "write_file",
            "run_command",
        }
    ),
    ToolActor.VERIFIER: frozenset({"run_command"}),
    ToolActor.SUPERVISOR_READ: frozenset(
        {"read_file", "list_directory", "search_files", "search_code"}
    ),
    ToolActor.PLANNER: frozenset(),
    ToolActor.REVIEWER: frozenset(),
    ToolActor.SECURITY: frozenset(),
}


class ToolProfile(BaseModel):
    actor: ToolActor
    allowed_tools: frozenset[str]
    max_calls: int = Field(ge=0)
    max_writes: int = Field(ge=0)
    max_commands: int = Field(ge=0)
    max_output_bytes: int = Field(ge=1)
    max_single_output_bytes: int = Field(ge=1)

    @classmethod
    def for_actor(
        cls,
        actor: ToolActor,
        *,
        max_calls: int = 30,
        max_writes: int = 12,
        max_commands: int = 8,
        max_output_bytes: int = 200_000,
        max_single_output_bytes: int = 40_000,
        spec_max_writes: int = 2,
        spec_max_commands: int = 2,
    ) -> "ToolProfile":
        # The spec author gets a deliberately tiny mutation budget: one test file
        # and the run that proves it fails.  Anything more is out of its remit.
        writes = {
            ToolActor.IMPLEMENTER: max_writes,
            ToolActor.SPEC: spec_max_writes,
        }.get(actor, 0)
        commands = {
            ToolActor.IMPLEMENTER: max_commands,
            ToolActor.VERIFIER: max_commands,
            ToolActor.SPEC: spec_max_commands,
        }.get(actor, 0)
        return cls(
            actor=actor,
            allowed_tools=_ALLOWED_BY_ACTOR[actor],
            max_calls=max_calls,
            max_writes=writes,
            max_commands=commands,
            max_output_bytes=max_output_bytes,
            max_single_output_bytes=max_single_output_bytes,
        )


class ToolObservation(BaseModel):
    call_id: UUID
    task_id: UUID
    actor: ToolActor
    tool_name: str
    effect: ToolEffect
    success: bool
    error_code: ToolErrorCode | None = None
    started_at: datetime
    duration_ms: int = Field(ge=0)
    attempts: int = Field(ge=0)
    output_bytes: int = Field(ge=0)
    truncated: bool = False
    cache_hit: bool = False
    idempotency_key_hash: str | None = None
    argument_names: list[str] = Field(default_factory=list)
    approval_request_id: UUID | None = None
    approval_decided_by: str | None = None


_PROTECTED_PARTS = {
    ".env",
    ".git",
    ".ssh",
    ".aws",
    ".gnupg",
    "credentials",
    "secrets",
}
_PROTECTED_FILENAMES = {"id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"}
_PROTECTED_SUFFIXES = {".pem", ".key", ".p12", ".pfx"}
_SECRET_PATTERNS = [
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"\bgsk_[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    # Segmented keys such as sk-live-… and sk-proj-… are the common shape, so the
    # token must be allowed to contain separators rather than ending at the first.
    re.compile(r"\bsk-[A-Za-z0-9][A-Za-z0-9_-]{18,}\b"),
    re.compile(r"\bnvapi-[A-Za-z0-9_-]{20,}\b"),
]
_TRANSIENT_MARKERS = (
    "temporarily unavailable",
    "connection reset",
    "connection closed",
    "timeout",
    "timed out",
    "broken pipe",
)
_CONSEQUENTIAL_TOOLS = {
    "delete_file",
    "move_file",
    "create_repo",
    "push_workspace_files",
    "create_or_update_file",
    "navigate",
    "screenshot",
    "click",
    "fill_input",
    "create_pull_request",
    "create_issue",
}


class GovernedToolScope:
    """Task-and-agent-bound capability with fail-closed runtime enforcement."""

    def __init__(
        self,
        backend: Any,
        task_id: UUID,
        profile: ToolProfile,
        workspace_root: Path | None = None,
        approval_service: ApprovalService | None = None,
    ) -> None:
        self.backend = backend
        self.task_id = task_id
        self.profile = profile
        self.workspace_root = workspace_root.resolve() if workspace_root else None
        self.approval_service = approval_service
        self.observations: list[ToolObservation] = []
        self._calls = 0
        self._writes = 0
        self._commands = 0
        self._output_bytes = 0
        self._sequence = 0
        self._idempotent_results: dict[str, tuple[str, ToolResult]] = {}

    def get_tool_names(self) -> list[str]:
        available = set(self.backend.get_tool_names())
        return sorted(available & set(self.profile.allowed_tools) & set(CONTRACTS))

    def get_schemas(
        self, tool_names: list[str] | None = None
    ) -> list[dict[str, Any]]:
        allowed = set(self.get_tool_names())
        requested = allowed if tool_names is None else allowed & set(tool_names)
        return [
            {
                "name": name,
                "description": CONTRACTS[name].description,
                "parameters": CONTRACTS[name].arguments_model.model_json_schema(),
            }
            for name in sorted(requested)
        ]

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        started_at = datetime.now(timezone.utc)
        started = monotonic()
        self._sequence += 1
        contract = CONTRACTS.get(tool_name)
        call_id = uuid5(
            NAMESPACE_URL,
            f"{self.task_id}:{self.profile.actor.value}:{self._sequence}:{tool_name}",
        )
        if contract is None or tool_name not in self.profile.allowed_tools:
            code = (
                ToolErrorCode.APPROVAL_REQUIRED
                if tool_name in _CONSEQUENTIAL_TOOLS
                else ToolErrorCode.UNAUTHORIZED
            )
            return self._deny(
                call_id,
                tool_name,
                contract.effect if contract else ToolEffect.EXECUTE,
                code,
                "Consequential action is not approved for this capability"
                if code == ToolErrorCode.APPROVAL_REQUIRED
                else "Tool is not authorized for this agent capability",
                started_at,
                started,
                arguments,
            )
        try:
            typed = contract.arguments_model.model_validate(arguments)
        except ValidationError as exc:
            return self._deny(
                call_id,
                tool_name,
                contract.effect,
                ToolErrorCode.INVALID_ARGUMENTS,
                _validation_error(exc),
                started_at,
                started,
                arguments,
            )
        normalized = typed.model_dump(exclude_none=True)
        idempotency_key = normalized.pop("idempotency_key", None)
        policy_error = _policy_error(
            tool_name, normalized, workspace_root=self.workspace_root
        )
        if policy_error:
            return self._deny(
                call_id,
                tool_name,
                contract.effect,
                policy_error[0],
                policy_error[1],
                started_at,
                started,
                normalized,
            )
        budget_error = self._budget_error(contract.effect)
        if budget_error:
            return self._deny(
                call_id,
                tool_name,
                contract.effect,
                ToolErrorCode.BUDGET_EXCEEDED,
                budget_error,
                started_at,
                started,
                normalized,
            )
        approval_request_id: UUID | None = None
        approval_decided_by: str | None = None
        if contract.approval_required:
            if self.approval_service is None or not self.approval_service.enabled:
                return self._deny(
                    call_id, tool_name, contract.effect, ToolErrorCode.APPROVAL_REQUIRED,
                    "Human approval service is unavailable; action denied",
                    started_at, started, normalized,
                )
            request = await self.approval_service.request(
                self.task_id, self.profile.actor.value, tool_name, normalized
            )
            approval_request_id = request.request_id
            decision = await self.approval_service.await_decision(request)
            if decision != ApprovalStatus.CONSUMED:
                decided = await self.approval_service.store.get(request.request_id)
                return self._deny(
                    call_id, tool_name, contract.effect, ToolErrorCode.APPROVAL_REQUIRED,
                    f"Human approval was {decision.value}", started_at, started, normalized,
                    approval_request_id=request.request_id,
                    approval_decided_by=decided.decided_by if decided else None,
                )
            consumed = await self.approval_service.store.get(request.request_id)
            approval_decided_by = consumed.decided_by if consumed else None
        args_hash = hashlib.sha256(
            (
                tool_name
                + ":"
                + json.dumps(normalized, sort_keys=True, separators=(",", ":"))
            ).encode()
        ).hexdigest()
        idem_hash = (
            hashlib.sha256(idempotency_key.encode()).hexdigest()
            if idempotency_key
            else None
        )
        if idempotency_key:
            cached = self._idempotent_results.get(idempotency_key)
            if cached:
                if cached[0] != args_hash:
                    return self._deny(
                        call_id,
                        tool_name,
                        contract.effect,
                        ToolErrorCode.POLICY_DENIED,
                        "Idempotency key was reused with different arguments",
                        started_at,
                        started,
                        normalized,
                    )
                cached_result = cached[1].model_copy(deep=True)
                output_bytes = len(
                    json.dumps(cached_result.output, default=str).encode()
                )
                if self._output_bytes + output_bytes > self.profile.max_output_bytes:
                    return self._deny(
                        call_id,
                        tool_name,
                        contract.effect,
                        ToolErrorCode.BUDGET_EXCEEDED,
                        "Agent tool output budget exceeded",
                        started_at,
                        started,
                        normalized,
                    )
                self._consume_call(contract.effect)
                self._output_bytes += output_bytes
                observation = self._observation(
                    call_id,
                    tool_name,
                    contract.effect,
                    cached_result.success,
                    None,
                    started_at,
                    started,
                    0,
                    output_bytes,
                    False,
                    idem_hash,
                    normalized,
                    cache_hit=True,
                    approval_request_id=approval_request_id,
                    approval_decided_by=approval_decided_by,
                )
                self.observations.append(observation)
                return cached_result.model_copy(
                    update={
                        "metadata": {
                            "governance": observation.model_dump(mode="json")
                        }
                    }
                )

        self._consume_call(contract.effect)
        attempts = 0
        result: ToolResult
        while True:
            attempts += 1
            result = await self.backend.execute(tool_name, normalized)
            if not (
                contract.retryable
                and attempts == 1
                and not result.success
                and _is_transient(result.error)
            ):
                break
            await asyncio.sleep(0)

        error_code = None
        if tool_name == "run_command" and not _valid_docker_result(result):
            result = ToolResult(
                tool_name=tool_name,
                success=False,
                output=None,
                error="Command result lacks restricted Docker execution evidence",
            )
            error_code = ToolErrorCode.INVALID_EVIDENCE
        elif _contains_secret(result.output) or _contains_secret(result.error):
            result = ToolResult(
                tool_name=tool_name,
                success=False,
                output=None,
                error="Tool output contained secret-like material and was suppressed",
            )
            error_code = ToolErrorCode.SECRET_DETECTED
        elif not result.success:
            error_code = (
                ToolErrorCode.TRANSIENT
                if _is_transient(result.error)
                else ToolErrorCode.BACKEND_FAILED
            )

        output, output_bytes, truncated = _bound_output(
            result.output, self.profile.max_single_output_bytes
        )
        if self._output_bytes + output_bytes > self.profile.max_output_bytes:
            result = ToolResult(
                tool_name=tool_name,
                success=False,
                output=None,
                error="Agent tool output budget exceeded",
            )
            output, output_bytes, truncated = None, 0, False
            error_code = ToolErrorCode.BUDGET_EXCEEDED
        else:
            result = result.model_copy(update={"output": output})
            self._output_bytes += output_bytes

        observation = self._observation(
            call_id,
            tool_name,
            contract.effect,
            result.success,
            error_code,
            started_at,
            started,
            attempts,
            output_bytes,
            truncated,
            idem_hash,
            normalized,
            approval_request_id=approval_request_id,
            approval_decided_by=approval_decided_by,
        )
        result = result.model_copy(
            update={"metadata": {"governance": observation.model_dump(mode="json")}}
        )
        self.observations.append(observation)
        if idempotency_key and result.success:
            self._idempotent_results[idempotency_key] = (
                args_hash,
                result.model_copy(deep=True),
            )
        return result

    def _budget_error(self, effect: ToolEffect) -> str | None:
        if self._calls >= self.profile.max_calls:
            return "Agent tool-call budget exhausted"
        if effect == ToolEffect.WRITE and self._writes >= self.profile.max_writes:
            return "Agent write-call budget exhausted"
        if effect == ToolEffect.EXECUTE and self._commands >= self.profile.max_commands:
            return "Agent command-call budget exhausted"
        return None

    def _consume_call(self, effect: ToolEffect) -> None:
        self._calls += 1
        if effect == ToolEffect.WRITE:
            self._writes += 1
        if effect == ToolEffect.EXECUTE:
            self._commands += 1

    def _deny(
        self,
        call_id: UUID,
        tool_name: str,
        effect: ToolEffect,
        code: ToolErrorCode,
        message: str,
        started_at: datetime,
        started: float,
        arguments: dict[str, Any],
        approval_request_id: UUID | None = None,
        approval_decided_by: str | None = None,
    ) -> ToolResult:
        observation = self._observation(
            call_id,
            tool_name,
            effect,
            False,
            code,
            started_at,
            started,
            0,
            0,
            False,
            None,
            arguments,
            approval_request_id=approval_request_id,
            approval_decided_by=approval_decided_by,
        )
        self.observations.append(observation)
        logger.warning(
            "tool_policy_denied",
            task_id=str(self.task_id),
            actor=self.profile.actor.value,
            tool=tool_name,
            error_code=code.value,
            argument_names=sorted(arguments),
        )
        return ToolResult(
            tool_name=tool_name,
            success=False,
            output=None,
            error=message,
            metadata={"governance": observation.model_dump(mode="json")},
        )

    def _observation(
        self,
        call_id: UUID,
        tool_name: str,
        effect: ToolEffect,
        success: bool,
        error_code: ToolErrorCode | None,
        started_at: datetime,
        started: float,
        attempts: int,
        output_bytes: int,
        truncated: bool,
        idempotency_key_hash: str | None,
        arguments: dict[str, Any],
        cache_hit: bool = False,
        approval_request_id: UUID | None = None,
        approval_decided_by: str | None = None,
    ) -> ToolObservation:
        return ToolObservation(
            call_id=call_id,
            task_id=self.task_id,
            actor=self.profile.actor,
            tool_name=tool_name,
            effect=effect,
            success=success,
            error_code=error_code,
            started_at=started_at,
            duration_ms=max(0, int((monotonic() - started) * 1_000)),
            attempts=attempts,
            output_bytes=output_bytes,
            truncated=truncated,
            cache_hit=cache_hit,
            idempotency_key_hash=idempotency_key_hash,
            argument_names=sorted(arguments),
            approval_request_id=approval_request_id,
            approval_decided_by=approval_decided_by,
        )


def _policy_error(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    workspace_root: Path | None = None,
) -> tuple[ToolErrorCode, str] | None:
    if _contains_secret(arguments):
        return ToolErrorCode.SECRET_DETECTED, "Secret-like arguments cannot be sent to a tool or approval UI"
    for key in ("file_path", "path", "source", "destination", "output_path"):
        value = arguments.get(key)
        if isinstance(value, str):
            error = _path_error(value, workspace_root)
            if error:
                return ToolErrorCode.POLICY_DENIED, error
    if tool_name in {"write_file", "create_or_update_file"} and _contains_secret(arguments.get("content")):
        return ToolErrorCode.SECRET_DETECTED, "Secret-like content cannot be written"
    if tool_name == "run_command":
        if _contains_secret(arguments.get("command")):
            return ToolErrorCode.SECRET_DETECTED, "Secret-like command text is not allowed"
        error = command_policy_error(str(arguments.get("command", "")))
        if error:
            return ToolErrorCode.POLICY_DENIED, error
    return None


def _path_error(path: str, workspace_root: Path | None = None) -> str | None:
    normalized = path.replace("\\", "/")
    parts = [part.lower() for part in normalized.split("/") if part not in {"", "."}]
    if normalized.startswith("/") or ".." in parts:
        return "Paths must be repository-relative and cannot traverse"
    if any(part in _PROTECTED_PARTS or part.startswith(".env.") for part in parts):
        return "Protected repository metadata or secret path is not accessible"
    filename = parts[-1] if parts else ""
    if filename in _PROTECTED_FILENAMES or Path(filename).suffix in _PROTECTED_SUFFIXES:
        return "Private key and credential files are not accessible"
    if workspace_root is not None:
        resolved = (workspace_root / path).resolve()
        try:
            relative = resolved.relative_to(workspace_root)
        except ValueError:
            return "Resolved path escapes the task repository"
        resolved_parts = [part.lower() for part in relative.parts]
        resolved_filename = resolved_parts[-1] if resolved_parts else ""
        if (
            any(
                part in _PROTECTED_PARTS or part.startswith(".env.")
                for part in resolved_parts
            )
            or resolved_filename in _PROTECTED_FILENAMES
            or Path(resolved_filename).suffix in _PROTECTED_SUFFIXES
        ):
            return "Resolved path targets protected secret material"
    return None


def command_policy_error(command: str) -> str | None:
    """Return why *command* is not allowed for autonomous agents, else None.

    Public so any component that proposes a command from an untrusted source
    (recalled memory, repository metadata) can apply the same policy before the
    command reaches an agent prompt or the execution backend.
    """
    if any(character in command for character in ("\n", "\r", ";", "&", "|", ">", "<", "`")):
        return "Shell composition and redirection are not allowed"
    try:
        tokens = shlex.split(command)
    except ValueError:
        return "Command could not be parsed safely"
    if not tokens:
        return "Command is empty"
    executable = tokens[0].rsplit("/", 1)[-1]
    if executable in {"pytest", "ruff", "mypy", "pyright", "bandit"}:
        return None
    if executable in {"python", "python3"}:
        if len(tokens) >= 3 and tokens[1] == "-m" and tokens[2] in {
            "pytest",
            "compileall",
            "py_compile",
        }:
            return None
        return "Python commands are limited to approved verification modules"
    if executable == "git":
        if len(tokens) >= 2 and tokens[1] in {"diff", "status"}:
            return None
        return "Git commands are limited to read-only diff and status"
    if executable == "uv" and len(tokens) >= 3 and tokens[1] == "run":
        return command_policy_error(shlex.join(tokens[2:]))
    return f"Executable '{executable}' is not allowlisted for autonomous agents"


def _contains_secret(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, dict):
        return any(_contains_secret(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_secret(item) for item in value)
    text = str(value)
    return any(pattern.search(text) for pattern in _SECRET_PATTERNS)


def _valid_docker_result(result: ToolResult) -> bool:
    if not isinstance(result.output, dict):
        return False
    return (
        result.output.get("backend") == "docker"
        and isinstance(result.output.get("image"), str)
        and bool(result.output.get("image"))
    )


def _is_transient(error: str | None) -> bool:
    lowered = (error or "").lower()
    return any(marker in lowered for marker in _TRANSIENT_MARKERS)


def _bound_output(value: Any, limit: int) -> tuple[Any, int, bool]:
    encoded = json.dumps(value, default=str).encode()
    if len(encoded) <= limit:
        return value, len(encoded), False
    if isinstance(value, str):
        bounded = value.encode()[:limit].decode(errors="ignore")
        return bounded, len(bounded.encode()), True
    if isinstance(value, list):
        bounded: list[Any] = []
        for item in value:
            candidate = [*bounded, item]
            if len(json.dumps(candidate, default=str).encode()) > limit:
                break
            bounded.append(item)
        return bounded, len(json.dumps(bounded, default=str).encode()), True
    if isinstance(value, dict):
        bounded = dict(value)
        for key in ("stdout", "stderr"):
            if isinstance(bounded.get(key), str):
                bounded[key] = bounded[key][: max(0, limit // 2)]
        encoded_bounded = json.dumps(bounded, default=str).encode()
        if len(encoded_bounded) <= limit:
            return bounded, len(encoded_bounded), True
    return None, 0, True


def _validation_error(exc: ValidationError) -> str:
    fields = sorted(
        ".".join(str(part) for part in item["loc"]) for item in exc.errors()
    )
    return f"Tool arguments do not match the typed contract: {', '.join(fields)}"
