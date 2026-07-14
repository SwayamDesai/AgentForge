"""Disposable, resource-bounded Docker command execution.

The Docker CLI is always invoked with an argument vector and ``shell=False``.
Only the selected task directory is mounted. Host environment variables are
not forwarded into the container, and execution never falls back to the host.
"""

from __future__ import annotations

import os
import fcntl
import math
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, TextIO
from uuid import uuid4

import structlog

from src.execution.models import CommandExecutionResult

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class ContainerExecutionConfig:
    image: str = "agentforge-executor:py312"
    cpu_limit: float = 1.0
    memory_mb: int = 512
    pids_limit: int = 128
    tmpfs_mb: int = 64
    max_timeout_seconds: int = 300
    max_output_bytes: int = 64_000
    max_concurrency: int = 2
    lease_dir: Path = Path("./workspace/.execution-locks")

    @classmethod
    def from_env(cls) -> "ContainerExecutionConfig":
        return cls(
            image=os.environ.get("EXECUTION_CONTAINER_IMAGE", cls.image),
            cpu_limit=float(os.environ.get("EXECUTION_CPU_LIMIT", cls.cpu_limit)),
            memory_mb=int(os.environ.get("EXECUTION_MEMORY_MB", cls.memory_mb)),
            pids_limit=int(os.environ.get("EXECUTION_PIDS_LIMIT", cls.pids_limit)),
            tmpfs_mb=int(os.environ.get("EXECUTION_TMPFS_MB", cls.tmpfs_mb)),
            max_timeout_seconds=int(
                os.environ.get("EXECUTION_MAX_TIMEOUT_SECONDS", cls.max_timeout_seconds)
            ),
            max_output_bytes=int(
                os.environ.get("EXECUTION_MAX_OUTPUT_BYTES", cls.max_output_bytes)
            ),
            max_concurrency=int(
                os.environ.get("EXECUTION_MAX_CONCURRENCY", cls.max_concurrency)
            ),
            lease_dir=Path(os.environ.get("EXECUTION_LEASE_DIR", str(cls.lease_dir))),
        )


class _ExecutionLease:
    """Cross-process local-host bulkhead backed by advisory file locks."""

    def __init__(self, directory: Path | str, slots: int) -> None:
        self.directory = Path(directory).expanduser().resolve()
        self.slots = slots
        self._file: TextIO | None = None

    def acquire(self, deadline: float) -> bool:
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        while time.monotonic() < deadline:
            for slot in range(self.slots):
                handle = (self.directory / f"slot-{slot}.lock").open("a+")
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self._file = handle
                    return True
                except BlockingIOError:
                    handle.close()
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
        return False

    def release(self) -> None:
        if self._file is None:
            return
        handle = self._file
        self._file = None
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


class DockerCommandExecutor:
    """Runs each command in a newly created and always-removed container."""

    def __init__(self, workspace: Path | str, config: ContainerExecutionConfig | None = None):
        self.workspace = Path(workspace).expanduser().resolve()
        if not self.workspace.is_dir():
            raise ValueError(f"Execution workspace does not exist: {self.workspace}")
        self.config = config or ContainerExecutionConfig.from_env()
        self._validate_config()

    def execute(self, command: str, timeout: int = 60) -> CommandExecutionResult:
        started = time.monotonic()
        timeout = max(1, min(int(timeout), self.config.max_timeout_seconds))
        deadline = started + timeout
        self.reap_stale_containers()
        lease = _ExecutionLease(self.config.lease_dir, self.config.max_concurrency)
        if not lease.acquire(deadline):
            return self._result(
                started, success=False, timed_out=True, error="Execution capacity wait timed out"
            )

        container_name = f"agentforge-{uuid4().hex}"
        container_id: str | None = None
        image_id = self._image_id(self._remaining(deadline))
        if image_id is None:
            lease.release()
            return self._result(
                started,
                success=False,
                error=f"Execution image is unavailable locally: {self.config.image}",
            )

        try:
            create = subprocess.run(
                self.build_create_argv(container_name, command, timeout, deadline),
                capture_output=True,
                check=False,
                timeout=self._remaining(deadline),
            )
            if create.returncode != 0:
                return self._result(
                    started,
                    success=False,
                    stderr=self._decode(create.stderr),
                    error="Docker could not create the execution container",
                    image_id=image_id,
                )
            container_id = self._decode(create.stdout).strip() or None
            return self._start_and_collect(
                container_name, container_id, image_id, deadline, timeout, started
            )
        except subprocess.TimeoutExpired:
            return self._result(
                started,
                success=False,
                timed_out=True,
                error=f"Command timed out after {timeout}s",
                container_id=container_id,
                image_id=image_id,
            )
        except OSError as exc:
            return self._result(
                started,
                success=False,
                error=f"Docker execution unavailable: {exc}",
                container_id=container_id,
                image_id=image_id,
            )
        finally:
            self._remove(container_name)
            lease.release()

    def build_create_argv(
        self,
        container_name: str,
        command: str,
        timeout: int = 60,
        deadline: float | None = None,
    ) -> list[str]:
        """Return the complete security policy as Docker CLI arguments."""
        uid_gid = f"{os.getuid()}:{os.getgid()}"
        memory = f"{self.config.memory_mb}m"
        remaining_timeout = (
            max(1, math.ceil(deadline - time.monotonic()))
            if deadline is not None
            else timeout
        )
        epoch_deadline = math.ceil(time.time() + remaining_timeout)
        return [
            "docker", "create", "--name", container_name,
            "--label", "agentforge.execution=true",
            "--label", f"agentforge.deadline={epoch_deadline}",
            "--rm",
            "--pull", "never",
            "--network", "none",
            "--read-only",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges:true",
            "--security-opt", "seccomp=builtin",
            "--pids-limit", str(self.config.pids_limit),
            "--memory", memory,
            "--memory-swap", memory,
            "--cpus", str(self.config.cpu_limit),
            "--ulimit", "nofile=1024:1024",
            "--ulimit", "core=0:0",
            "--init",
            "--user", uid_gid,
            "--workdir", "/workspace",
            "--env", "HOME=/tmp",
            "--env", "CI=1",
            "--tmpfs", f"/tmp:rw,noexec,nosuid,nodev,size={self.config.tmpfs_mb}m",
            "--mount", f"type=bind,src={self.workspace},dst=/workspace",
            self.config.image,
            "/usr/bin/timeout", "--signal=TERM", "--kill-after=1s", f"{remaining_timeout}s",
            "/bin/sh", "-lc", command,
        ]

    def _start_and_collect(
        self,
        container_name: str,
        container_id: str | None,
        image_id: str,
        deadline: float,
        timeout: int,
        started: float,
    ) -> CommandExecutionResult:
        process = subprocess.Popen(
            ["docker", "start", "--attach", container_name],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        stdout_parts: list[bytes] = []
        stderr_parts: list[bytes] = []
        counter = {"total": 0}
        output_lock = threading.Lock()
        truncated = {"value": False}
        readers = [
            threading.Thread(
                target=self._drain,
                args=(process.stdout, stdout_parts, counter, truncated, output_lock),
                daemon=True,
            ),
            threading.Thread(
                target=self._drain,
                args=(process.stderr, stderr_parts, counter, truncated, output_lock),
                daemon=True,
            ),
        ]
        for reader in readers:
            reader.start()

        timed_out = False
        try:
            process.wait(timeout=self._remaining(deadline))
        except subprocess.TimeoutExpired:
            timed_out = True
            self._remove(container_name)
            process.kill()
            process.wait(timeout=5)
        finally:
            for reader in readers:
                reader.join(timeout=5)

        stdout = self._decode(b"".join(stdout_parts))
        stderr = self._decode(b"".join(stderr_parts))
        if timed_out:
            return self._result(
                started,
                success=False,
                timed_out=True,
                stdout=stdout,
                stderr=stderr,
                error=f"Command timed out after {timeout}s",
                truncated=truncated["value"],
                container_id=container_id,
                image_id=image_id,
            )

        exit_code = process.returncode
        internally_timed_out = exit_code == 124
        success = exit_code == 0
        return self._result(
            started,
            success=success,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=internally_timed_out,
            error=(
                None
                if success
                else f"Command timed out after {timeout}s"
                if internally_timed_out
                else f"Command exited with code {exit_code}"
            ),
            truncated=truncated["value"],
            container_id=container_id,
            image_id=image_id,
        )

    def _drain(
        self,
        stream: BinaryIO | None,
        parts: list[bytes],
        counter: dict[str, int],
        truncated: dict[str, bool],
        output_lock: threading.Lock,
    ) -> None:
        if stream is None:
            return
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            with output_lock:
                remaining = self.config.max_output_bytes - counter["total"]
                if remaining > 0:
                    parts.append(chunk[:remaining])
                    counter["total"] += min(len(chunk), remaining)
                if len(chunk) > remaining:
                    truncated["value"] = True

    def _image_id(self, timeout: float) -> str | None:
        try:
            result = subprocess.run(
                ["docker", "image", "inspect", self.config.image, "--format", "{{.Id}}"],
                capture_output=True,
                check=False,
                timeout=timeout,
            )
            return self._decode(result.stdout).strip() if result.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None

    @staticmethod
    def _remove(container_name: str) -> bool:
        try:
            result = subprocess.run(
                ["docker", "rm", "--force", container_name],
                capture_output=True,
                check=False,
                timeout=10,
            )
            error = DockerCommandExecutor._decode(result.stderr)
            success = result.returncode == 0 or "No such container" in error
            if "removal of container" in error and "already in progress" in error:
                success = DockerCommandExecutor._wait_until_removed(container_name)
            if not success:
                logger.error("execution_container_cleanup_failed", container=container_name, error=error)
            return success
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.error("execution_container_cleanup_failed", container=container_name, error=str(exc))
            return False

    @staticmethod
    def _wait_until_removed(container_name: str, timeout: float = 2.0) -> bool:
        """Wait for Docker's asynchronous ``--rm`` cleanup to become observable."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = subprocess.run(
                ["docker", "container", "inspect", container_name],
                capture_output=True,
                check=False,
            )
            if result.returncode != 0:
                return True
            time.sleep(0.02)
        return False

    def reap_stale_containers(self) -> int:
        """Force-remove labeled containers whose hard deadline has elapsed."""
        try:
            result = subprocess.run(
                [
                    "docker", "ps", "-a", "--filter", "label=agentforge.execution=true",
                    "--format", '{{.ID}} {{.Label "agentforge.deadline"}}',
                ],
                capture_output=True,
                check=False,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            return 0
        removed = 0
        now = int(time.time())
        for line in result.stdout.splitlines():
            container_id, _, deadline_text = line.partition(" ")
            try:
                stale = int(deadline_text) <= now
            except ValueError:
                stale = True
            if stale and self._remove(container_id):
                removed += 1
        if removed:
            logger.warning("stale_execution_containers_reaped", count=removed)
        return removed

    @staticmethod
    def _remaining(deadline: float) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired("container execution deadline", 0)
        return remaining

    def _result(
        self,
        started: float,
        *,
        success: bool,
        exit_code: int | None = None,
        stdout: str = "",
        stderr: str = "",
        timed_out: bool = False,
        error: str | None = None,
        truncated: bool = False,
        container_id: str | None = None,
        image_id: str | None = None,
    ) -> CommandExecutionResult:
        return CommandExecutionResult(
            success=success,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            duration_ms=round((time.monotonic() - started) * 1000),
            error=error,
            truncated=truncated,
            container_id=container_id,
            image=self.config.image,
            image_id=image_id,
        )

    def _validate_config(self) -> None:
        if self.config.cpu_limit <= 0 or self.config.cpu_limit > 8:
            raise ValueError("Container CPU limit must be between 0 and 8")
        for value, name in (
            (self.config.memory_mb, "memory_mb"),
            (self.config.pids_limit, "pids_limit"),
            (self.config.tmpfs_mb, "tmpfs_mb"),
            (self.config.max_output_bytes, "max_output_bytes"),
            (self.config.max_concurrency, "max_concurrency"),
        ):
            if value <= 0:
                raise ValueError(f"Container {name} must be positive")

    @staticmethod
    def _decode(value: bytes) -> str:
        return value.decode("utf-8", errors="replace")
