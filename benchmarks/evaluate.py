"""Code execution and scoring for HumanEval benchmark.

Each solution is run in a subprocess with a strict timeout so a hanging
solution never blocks the benchmark run.

pass@1 is the standard HumanEval metric: did the single generated solution
pass all test assertions?
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any


EXEC_TIMEOUT = 10  # seconds per problem


def extract_function(code: str, entry_point: str) -> str | None:
    """Pull the target function (and any helpers above it) out of *code*.

    Returns everything from the first import/def up to (and including) the
    target function block, or None if the entry_point is not found.
    """
    if not code:
        return None

    # Strip markdown fences if the LLM wrapped the code
    code = _strip_fences(code)

    # Check the entry point is actually present
    if entry_point not in code:
        return None

    return code


def run_solution(solution_code: str, problem: dict[str, Any]) -> dict[str, Any]:
    """Execute *solution_code* against the HumanEval test harness.

    Returns a dict:
        passed   bool   — True if all assertions passed
        error    str    — exception message on failure, "" on pass
        timeout  bool   — True if the process exceeded EXEC_TIMEOUT
    """
    entry_point: str = problem["entry_point"]
    test_code: str = problem["test"]  # contains `def check(candidate): ...`

    code = extract_function(solution_code, entry_point)
    if code is None:
        return {"passed": False, "error": f"entry_point '{entry_point}' not found in generated code", "timeout": False}

    # Build the full script: solution + test harness + call
    full_script = textwrap.dedent(f"""
{code}

{test_code}

check({entry_point})
""").lstrip()

    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as tf:
        tf.write(full_script)
        tmp_path = tf.name

    try:
        result = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=EXEC_TIMEOUT,
        )
        if result.returncode == 0:
            return {"passed": True, "error": "", "timeout": False}
        else:
            stderr = (result.stderr or result.stdout or "unknown error").strip()
            return {"passed": False, "error": stderr[-400:], "timeout": False}

    except subprocess.TimeoutExpired:
        return {"passed": False, "error": "execution timed out", "timeout": True}

    finally:
        Path(tmp_path).unlink(missing_ok=True)


def find_solution_in_workspace(workspace_dir: Path, task_id: str, entry_point: str) -> str | None:
    """Scan workspace/<task_id>/ for a .py file containing the entry_point function."""
    task_dir = workspace_dir / task_id
    if not task_dir.exists():
        return None

    for py_file in sorted(task_dir.rglob("*.py")):
        try:
            content = py_file.read_text(encoding="utf-8", errors="replace")
            if entry_point in content:
                return content
        except OSError:
            continue

    # Fallback: return the largest .py file found
    py_files = list(task_dir.rglob("*.py"))
    if py_files:
        largest = max(py_files, key=lambda p: p.stat().st_size)
        try:
            return largest.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    return None


def score_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate statistics from a list of per-problem result dicts."""
    total = len(results)
    if total == 0:
        return {"total": 0, "passed": 0, "failed": 0, "timed_out": 0, "pass_at_1": 0.0}

    passed = sum(1 for r in results if r.get("passed"))
    timed_out = sum(1 for r in results if r.get("timeout"))
    failed = total - passed

    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "timed_out": timed_out,
        "pass_at_1": round(passed / total * 100, 1),
    }


def print_report(
    multi_results: list[dict[str, Any]],
    baseline_results: list[dict[str, Any]] | None = None,
) -> None:
    """Print a formatted comparison table to stdout."""
    ma = score_results(multi_results)

    print("\n" + "=" * 62)
    print("  HumanEval Benchmark Results")
    print("=" * 62)
    print(f"  {'Metric':<22} {'Multi-Agent':>12}", end="")
    if baseline_results is not None:
        bl = score_results(baseline_results)
        print(f" {'Baseline (single)':>18}", end="")
    print()
    print("-" * 62)

    metrics = [
        ("Problems run", "total"),
        ("Passed", "passed"),
        ("Failed", "failed"),
        ("Timed out", "timed_out"),
        ("pass@1 (%)", "pass_at_1"),
    ]
    for label, key in metrics:
        val_ma = ma[key]
        row = f"  {label:<22} {str(val_ma):>12}"
        if baseline_results is not None:
            val_bl = bl[key]
            delta = ""
            if key == "pass_at_1":
                diff = val_ma - val_bl
                delta = f"  (+{diff:.1f}pp)" if diff >= 0 else f"  ({diff:.1f}pp)"
            row += f" {str(val_bl):>18}{delta}"
        print(row)

    print("=" * 62)
    print()


def _strip_fences(code: str) -> str:
    """Remove ```python ... ``` markdown fences if present."""
    code = code.strip()
    # Remove opening fence
    code = re.sub(r"^```(?:python)?\s*\n?", "", code)
    # Remove closing fence
    code = re.sub(r"\n?```\s*$", "", code)
    return code.strip()
