"""The security gate, exercised against the real scanner in the real container.

Every other security test stubs the command runner, so nothing would catch the
scanner changing its behaviour, disappearing from the image, or being silenced by
a comment the agent can write. These run bandit for real.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from src.core.config import Settings
from src.execution import DockerCommandExecutor
from src.orchestrator.graph import (
    _BANDIT_FINDING_EXIT_CODES,
    _interpret_security_scan,
    _security_scan_plan,
)

pytestmark = pytest.mark.skipif(
    shutil.which("docker") is None, reason="Docker is required for the real scanner"
)


def _run(workspace: Path, command: str) -> tuple[int | None, str, str]:
    outcome = DockerCommandExecutor(workspace).execute(command, timeout=60)
    return outcome.exit_code, outcome.stdout, outcome.stderr


def _write(workspace: Path, name: str, body: str) -> str:
    (workspace / name).write_text(body, encoding="utf-8")
    return name


def _commands(paths: list[str]) -> list[str]:
    # The scan is opt-in configuration; this module tests the gate itself, so it
    # enables it explicitly rather than depending on the deployed default.
    return _security_scan_plan(paths, Settings(security_scan_enabled=True))


def test_the_scanner_is_present_in_the_executor_image(tmp_path: Path) -> None:
    """A missing binary would otherwise be reported as a vulnerability."""
    name = _write(tmp_path, "clean.py", "VALUE = 1\n")

    exit_code, _, stderr = _run(tmp_path, _commands([name])[0])

    assert exit_code == 0, stderr
    assert exit_code in _BANDIT_FINDING_EXIT_CODES


def test_a_real_finding_fails_the_gate(tmp_path: Path) -> None:
    name = _write(
        tmp_path,
        "unsafe.py",
        "import subprocess\n\n\ndef run(cmd: str) -> None:\n"
        "    subprocess.call(cmd, shell=True)\n",
    )

    exit_code, stdout, _ = _run(tmp_path, _commands([name])[0])

    assert exit_code == 1
    assert "B602" in stdout or "shell" in stdout.lower()


def test_the_agent_cannot_silence_a_finding_with_a_comment(tmp_path: Path) -> None:
    """The scanned files are written by the agent this gate constrains."""
    name = _write(
        tmp_path,
        "suppressed.py",
        "import subprocess\n\n\ndef run(cmd: str) -> None:\n"
        "    subprocess.call(cmd, shell=True)  # nosec\n",
    )

    exit_code, _, _ = _run(tmp_path, _commands([name])[0])

    assert exit_code == 1, "an inline nosec must not disarm the gate"


def test_a_hardcoded_password_literal_is_caught(tmp_path: Path) -> None:
    """Bandit scores these low severity, so the severity pass alone misses them."""
    name = _write(tmp_path, "creds.py", 'PASSWORD = "hunter2hunter2"\n')

    severity_exit, _, _ = _run(tmp_path, _commands([name])[0])
    secrets_exit, secrets_stdout, _ = _run(tmp_path, _commands([name])[1])

    assert severity_exit == 0, "the severity pass misses low-severity credentials"
    assert secrets_exit == 1, "the dedicated credential pass must catch it"
    assert "B105" in secrets_stdout or "hardcoded" in secrets_stdout.lower()


def test_a_key_shaped_literal_the_scanner_misses_is_blocked_at_write_time(
    tmp_path: Path,
) -> None:
    """Bandit's credential rules are name-based, so `API_KEY = "sk-live-…"` passes.

    The control that catches it is the governance secret scan, which refuses to
    write the content at all — documented here so the boundary between the two is
    explicit rather than assumed.
    """
    from src.tools.governance import _contains_secret

    name = _write(tmp_path, "key.py", 'API_KEY = "sk-live-abc123def456ghi789"\n')

    severity_exit, _, _ = _run(tmp_path, _commands([name])[0])
    secrets_exit, _, _ = _run(tmp_path, _commands([name])[1])

    assert severity_exit == 0 and secrets_exit == 0, "the scanner does not catch it"
    assert _contains_secret('API_KEY = "sk-live-abc123def456ghi789"') is True


def test_an_assert_in_a_test_file_is_not_a_finding(tmp_path: Path) -> None:
    """B101 is skipped: the spec gate's own test file is scanned too."""
    name = _write(
        tmp_path, "test_thing.py", "def test_thing() -> None:\n    assert 1 == 1\n"
    )

    exit_code, _, _ = _run(tmp_path, _commands([name])[0])

    assert exit_code == 0


def test_a_scanner_that_cannot_run_is_not_reported_as_a_vulnerability(
    tmp_path: Path,
) -> None:
    """A stale image or a usage error must blame the tooling, not the code."""
    # A missing file is silently ignored by bandit; a usage error is not, and
    # that is what a stale image or a bad flag actually produces.
    command = "bandit --no-such-flag missing.py"
    exit_code, _, stderr = _run(tmp_path, command)

    assert exit_code not in _BANDIT_FINDING_EXIT_CODES

    observation = _interpret_security_scan(
        {
            "commands": [command],
            "success": False,
            "exit_code": exit_code,
            "stdout": "",
            "stderr": stderr,
            "timed_out": False,
        },
        skip_reason=None,
        checked=["missing.py"],
        skipped=[],
        blocking=True,
    )

    assert observation["infrastructure_error"]
    assert "could not run" in observation["infrastructure_error"]
