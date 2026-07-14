"""Security-boundary tests for disposable Docker execution."""

from __future__ import annotations

import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from src.execution import ContainerExecutionConfig, DockerCommandExecutor


def _executor(workspace: Path, **updates: object) -> DockerCommandExecutor:
    return DockerCommandExecutor(workspace, ContainerExecutionConfig(**updates))


def test_create_argv_contains_complete_security_policy(tmp_path: Path) -> None:
    argv = _executor(tmp_path).build_create_argv("fixed-name", "echo hello")
    joined = " ".join(argv)
    assert argv[:2] == ["docker", "create"]
    assert "--network none" in joined
    assert "--read-only" in argv
    assert "--cap-drop ALL" in joined
    assert "no-new-privileges:true" in argv
    assert "seccomp=builtin" in argv
    assert "--pids-limit 128" in joined
    assert "--memory 512m" in joined
    assert "--memory-swap 512m" in joined
    assert "--cpus 1.0" in joined
    assert "--pull never" in joined
    assert "--rm" in argv
    assert "agentforge.deadline=" in joined
    assert f"type=bind,src={tmp_path.resolve()},dst=/workspace" in argv
    assert argv[-4:] == ["60s", "/bin/sh", "-lc", "echo hello"]
    assert "/var/run/docker.sock" not in joined


def test_internal_deadline_uses_remaining_budget_not_original_timeout(tmp_path: Path) -> None:
    argv = _executor(tmp_path).build_create_argv(
        "fixed-name", "sleep 60", timeout=60, deadline=time.monotonic() + 2
    )
    internal_timeout = argv[argv.index("--kill-after=1s") + 1]
    assert internal_timeout in {"1s", "2s"}
    deadline_label = next(value for value in argv if value.startswith("agentforge.deadline="))
    assert int(deadline_label.split("=", 1)[1]) > int(time.time())


def test_workspace_write_and_security_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = tmp_path / "task ü with spaces"
    workspace.mkdir()
    outside = tmp_path / "host-secret.txt"
    outside.write_text("must-not-leak", encoding="utf-8")
    monkeypatch.setenv("AGENTFORGE_HOST_SECRET", "must-not-enter-container")
    result = _executor(workspace).execute(
        "printf safe > generated.txt; "
        "test ! -e /var/run/docker.sock; "
        "test ! -e /host-secret.txt; "
        "test -z \"${AGENTFORGE_HOST_SECRET:-}\"; "
        "test \"$(id -u)\" != 0; "
        "! touch /root-filesystem-must-be-read-only",
        timeout=15,
    )
    assert result.success is True, result.model_dump()
    assert (workspace / "generated.txt").read_text() == "safe"
    assert outside.read_text() == "must-not-leak"
    assert result.image_id and result.container_id


def test_network_is_disabled(tmp_path: Path) -> None:
    result = _executor(tmp_path).execute(
        "python - <<'PY'\nimport socket\ntry:\n    socket.create_connection(('1.1.1.1', 53), timeout=.5)\nexcept OSError:\n    print('network-blocked')\nelse:\n    raise SystemExit('network unexpectedly available')\nPY",
        timeout=10,
    )
    assert result.success is True
    assert "network-blocked" in result.stdout


def test_cgroup_limits_are_visible_inside_container(tmp_path: Path) -> None:
    result = _executor(tmp_path).execute(
        "cat /sys/fs/cgroup/memory.max; cat /sys/fs/cgroup/pids.max; cat /sys/fs/cgroup/cpu.max",
        timeout=10,
    )
    assert result.success is True
    lines = result.stdout.splitlines()
    assert lines[0] == str(512 * 1024 * 1024)
    assert lines[1] == "128"
    assert lines[2].split() == ["100000", "100000"]


def test_kernel_security_controls_are_active(tmp_path: Path) -> None:
    result = _executor(tmp_path).execute(
        "grep -E '^(NoNewPrivs|Seccomp|CapEff):' /proc/self/status", timeout=10
    )
    assert result.success is True
    assert "NoNewPrivs:\t1" in result.stdout
    assert "Seccomp:\t2" in result.stdout
    assert "CapEff:\t0000000000000000" in result.stdout


def test_nonzero_timeout_cleanup_and_output_bound(tmp_path: Path) -> None:
    executor = _executor(tmp_path, max_output_bytes=1024)
    failed = executor.execute("echo failure >&2; exit 7", timeout=10)
    truncated = executor.execute("python -c 'print(\"x\" * 5000)'", timeout=10)
    timed_out = executor.execute("sleep 5", timeout=1)
    assert failed.success is False and failed.exit_code == 7
    assert "failure" in failed.stderr
    assert truncated.success is True and truncated.truncated is True
    assert len(truncated.stdout.encode()) <= 1024
    assert timed_out.success is False and timed_out.timed_out is True
    if timed_out.container_id:
        inspect = subprocess.run(
            ["docker", "inspect", timed_out.container_id], capture_output=True, check=False
        )
        assert inspect.returncode != 0


def test_missing_image_fails_closed_without_running_command(tmp_path: Path) -> None:
    marker = tmp_path / "must-not-exist"
    result = _executor(tmp_path, image="agentforge-does-not-exist:test").execute(
        f"touch {marker.name}", timeout=5
    )
    assert result.success is False
    assert "unavailable locally" in (result.error or "")
    assert not marker.exists()


def test_host_environment_is_not_embedded_in_docker_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "never-copy-this")
    argv = _executor(tmp_path).build_create_argv("name", "env")
    assert all("never-copy-this" not in argument for argument in argv)
    assert "GROQ_API_KEY" not in " ".join(argv)


def test_concurrency_bulkhead_serializes_when_limit_is_one(tmp_path: Path) -> None:
    executor = _executor(tmp_path, max_concurrency=1)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: executor.execute("sleep .5", 5), range(2)))
    elapsed = time.monotonic() - started
    assert all(result.success for result in results)
    assert results[0].container_id != results[1].container_id
    assert elapsed >= 0.9


def test_no_execution_containers_are_left_behind() -> None:
    result = subprocess.run(
        [
            "docker", "ps", "-a", "--filter", "label=agentforge.execution=true",
            "--format", "{{.ID}}",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == ""


def test_bulkhead_is_shared_across_os_processes(tmp_path: Path) -> None:
    workspace = tmp_path / "shared workspace"
    workspace.mkdir()
    lease_dir = tmp_path / "leases"
    code = (
        "import sys; from src.execution import ContainerExecutionConfig, DockerCommandExecutor; "
        "cfg=ContainerExecutionConfig(max_concurrency=1, lease_dir=sys.argv[2]); "
        "r=DockerCommandExecutor(sys.argv[1], cfg).execute('sleep .6', 5); "
        "raise SystemExit(0 if r.success else 1)"
    )
    started = time.monotonic()
    processes = [
        subprocess.Popen([sys.executable, "-c", code, str(workspace), str(lease_dir)])
        for _ in range(2)
    ]
    assert all(process.wait(timeout=10) == 0 for process in processes)
    assert time.monotonic() - started >= 1.0


def test_abrupt_supervisor_death_still_has_bounded_container_lifetime(tmp_path: Path) -> None:
    code = (
        "import sys; from src.execution import ContainerExecutionConfig, DockerCommandExecutor; "
        "cfg=ContainerExecutionConfig(lease_dir=sys.argv[2]); "
        "DockerCommandExecutor(sys.argv[1], cfg).execute('sleep 60', 2)"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path), str(tmp_path / "leases")]
    )
    try:
        deadline = time.monotonic() + 3
        observed = False
        while time.monotonic() < deadline:
            running = subprocess.run(
                ["docker", "ps", "--filter", "label=agentforge.execution=true", "-q"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            if running:
                observed = True
                break
            time.sleep(0.05)
        assert observed
        process.kill()
        process.wait(timeout=5)

        deadline = time.monotonic() + 4
        remaining = "not-checked"
        while time.monotonic() < deadline:
            remaining = subprocess.run(
                ["docker", "ps", "-a", "--filter", "label=agentforge.execution=true", "-q"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            if not remaining:
                break
            time.sleep(0.1)
        assert remaining == ""
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


def test_stale_labeled_container_is_reaped(tmp_path: Path) -> None:
    created = subprocess.run(
        [
            "docker", "run", "--detach", "--label", "agentforge.execution=true",
            "--label", "agentforge.deadline=0", "agentforge-executor:py312", "sleep", "60",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    try:
        assert _executor(tmp_path).reap_stale_containers() >= 1
        inspect = subprocess.run(["docker", "inspect", created], capture_output=True, check=False)
        assert inspect.returncode != 0
    finally:
        subprocess.run(["docker", "rm", "--force", created], capture_output=True, check=False)
