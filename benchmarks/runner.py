"""Benchmark runners.

MultiAgentRunner  — submits tasks via the REST API, polls for completion,
                    reads generated code from workspace/.
BaselineRunner    — calls Anthropic API directly (single LLM call, no agents).

Both return a list of result dicts compatible with evaluate.score_results().
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any

import httpx

from benchmarks.evaluate import find_solution_in_workspace, run_solution

# ── Shared constants ──────────────────────────────────────────────────────────

TERMINAL_STATUSES = {"completed", "failed", "blocked"}
POLL_INTERVAL = 5       # seconds between GET /tasks/{id} polls
TASK_TIMEOUT = 600      # max seconds to wait for one task (10 min)


# ── Direct multi-agent runner (no HTTP, no server needed) ────────────────────

class DirectMultiAgentRunner:
    """Runs the orchestrator in-process — no API server required.

    Faster than MultiAgentRunner because there's no HTTP overhead, no DB
    round-trips for polling, and no SSE plumbing. Ideal for benchmarking.
    """

    def __init__(self, workspace_dir: Path | str = "./workspace") -> None:
        self.workspace_dir = Path(workspace_dir)
        self._orchestrator: Any = None
        self._settings: Any = None

    async def _ensure_init(self) -> None:
        if self._orchestrator:
            return
        from src.core.config import Settings
        from src.core.llm import LLMProvider
        from src.mcp.client import MCPClientManager
        from src.tools.registry import ToolRegistry
        from src.rag.retriever import RAGRetriever
        from src.orchestrator.graph import Orchestrator

        self._settings = Settings()
        self._settings.workspace_dir.mkdir(parents=True, exist_ok=True)

        from src.memory.episodic import SemanticEpisodicMemory

        llm = LLMProvider(self._settings)
        mcp = MCPClientManager(self._settings)
        await mcp.start()
        fallback = ToolRegistry(str(self._settings.workspace_dir))
        tools = mcp if mcp.get_tool_names() else fallback
        rag = RAGRetriever(self._settings, llm)

        episodic_memory = None
        if self._settings.episodic_memory_enabled:
            try:
                episodic_memory = SemanticEpisodicMemory(self._settings.qdrant_url, llm)
            except Exception:
                pass

        self._orchestrator = Orchestrator(self._settings, llm, tools, rag, episodic_memory=episodic_memory)

    async def run(self, problems: list[dict[str, Any]]) -> list[dict[str, Any]]:
        await self._ensure_init()
        results = []
        for i, problem in enumerate(problems):
            result = await self._run_one(problem, i, len(problems))
            results.append(result)
        return results

    async def _run_one(
        self, problem: dict[str, Any], idx: int, total: int
    ) -> dict[str, Any]:
        from src.core.models import Task
        task_id_str = problem["task_id"]
        entry_point = problem["entry_point"]
        print(f"[{idx+1}/{total}] Direct    {task_id_str} ({entry_point})")

        task = Task(
            title=f"HumanEval: {entry_point}",
            description=_build_task_description(problem),
        )

        try:
            result = await self._orchestrator.run(task)
        except Exception as exc:
            print(f"[{idx+1}/{total}] ERROR {task_id_str}: {exc}")
            return _error_result(problem, str(exc))

        # Find generated code in workspace (task subdir first)
        code = find_solution_in_workspace(
            self._settings.workspace_dir, str(task.task_id), entry_point
        )
        # Fallback 1: check workspace root (doc agent may have written there without proxy)
        if code is None:
            root_sol = self._settings.workspace_dir / "solution.py"
            if root_sol.exists():
                content = root_sol.read_text(encoding="utf-8", errors="replace")
                if entry_point in content:
                    code = content
        # Fallback 2: local Ollama models sometimes output code as plain text instead
        # of calling write_file. Extract any Python code block from the agent output.
        if code is None:
            code = _extract_code_from_agent_result(result, entry_point)
            if code is not None:
                task_dir = self._settings.workspace_dir / str(task.task_id)
                task_dir.mkdir(parents=True, exist_ok=True)
                (task_dir / "solution.py").write_text(code, encoding="utf-8")
        if code is None:
            return _error_result(problem, "no code found in workspace")

        eval_r = run_solution(code, problem)
        status = "PASS" if eval_r["passed"] else "FAIL"
        print(f"[{idx+1}/{total}] {status:<4}  {task_id_str} (direct)")

        return {
            "problem_id": task_id_str,
            "api_task_id": str(task.task_id),
            "entry_point": entry_point,
            "passed": eval_r["passed"],
            "error": eval_r["error"],
            "timeout": eval_r["timeout"],
            "mode": "multi_agent_direct",
        }


# ── Multi-agent runner (via HTTP API) ─────────────────────────────────────────

class MultiAgentRunner:
    """Drives the multi-agent pipeline via the HTTP API for each HumanEval problem."""

    def __init__(
        self,
        api_url: str = "http://localhost:8000",
        workspace_dir: Path | str = "./workspace",
        concurrency: int = 1,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.workspace_dir = Path(workspace_dir)
        self.concurrency = concurrency

    async def run(self, problems: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run all problems, respecting concurrency limit. Returns result list."""
        semaphore = asyncio.Semaphore(self.concurrency)

        async def _bounded(problem: dict[str, Any], idx: int) -> dict[str, Any]:
            async with semaphore:
                return await self._run_one(problem, idx, len(problems))

        tasks = [_bounded(p, i) for i, p in enumerate(problems)]
        return await asyncio.gather(*tasks)

    async def _run_one(
        self, problem: dict[str, Any], idx: int, total: int
    ) -> dict[str, Any]:
        task_id_str = problem["task_id"]
        entry_point = problem["entry_point"]
        print(f"[{idx+1}/{total}] Starting  {task_id_str} ({entry_point})")

        description = _build_task_description(problem)

        async with httpx.AsyncClient(timeout=30) as client:
            # Submit
            try:
                resp = await client.post(
                    f"{self.api_url}/tasks/run",
                    json={"title": f"HumanEval: {entry_point}", "description": description},
                )
                resp.raise_for_status()
                data = resp.json()
                api_task_id: str = data["task_id"]
            except Exception as exc:
                print(f"[{idx+1}/{total}] SUBMIT ERROR {task_id_str}: {exc}")
                return _error_result(problem, str(exc))

        # Poll for completion
        code = await self._poll_and_collect(api_task_id, task_id_str, idx, total)

        if code is None:
            return _error_result(problem, "no code found in workspace")

        # Evaluate
        eval_r = run_solution(code, problem)
        status = "PASS" if eval_r["passed"] else "FAIL"
        print(f"[{idx+1}/{total}] {status:<4}  {task_id_str}")

        return {
            "problem_id": task_id_str,
            "api_task_id": api_task_id,
            "entry_point": entry_point,
            "passed": eval_r["passed"],
            "error": eval_r["error"],
            "timeout": eval_r["timeout"],
            "mode": "multi_agent",
        }

    async def _poll_and_collect(
        self, api_task_id: str, label: str, idx: int, total: int
    ) -> str | None:
        deadline = time.monotonic() + TASK_TIMEOUT
        async with httpx.AsyncClient(timeout=10) as client:
            while time.monotonic() < deadline:
                try:
                    r = await client.get(f"{self.api_url}/tasks/{api_task_id}")
                    if r.status_code == 200:
                        task_data = r.json()
                        status = task_data.get("status", "")
                        if status in TERMINAL_STATUSES:
                            break
                except Exception:
                    pass
                await asyncio.sleep(POLL_INTERVAL)
            else:
                print(f"[{idx+1}/{total}] TIMEOUT polling {label}")
                return None

        # Read generated file from workspace
        problem_entry = label.split("/")[-1]  # "HumanEval/42" → not useful; use api_task_id dir
        code = find_solution_in_workspace(self.workspace_dir, api_task_id, problem_entry)
        return code


# ── Baseline runner ───────────────────────────────────────────────────────────

class BaselineRunner:
    """Single LLM call per problem — no agents, no tools.

    Auto-detects provider from model name:
        - model starts with "ollama:" or no anthropic key → Ollama
        - anything else                                   → Anthropic
    """

    def __init__(
        self,
        model: str = "deepseek-coder-v2:16b",
        concurrency: int = 1,
    ) -> None:
        self.model = model
        # Ollama is slow — keep concurrency low to avoid OOM
        self.concurrency = concurrency
        self._use_ollama = model.startswith("ollama:") or ":" in model

    async def run(self, problems: list[dict[str, Any]]) -> list[dict[str, Any]]:
        semaphore = asyncio.Semaphore(self.concurrency)

        async def _bounded(problem: dict[str, Any], idx: int) -> dict[str, Any]:
            async with semaphore:
                return await self._run_one(problem, idx, len(problems))

        tasks = [_bounded(p, i) for i, p in enumerate(problems)]
        return await asyncio.gather(*tasks)

    async def _run_one(
        self, problem: dict[str, Any], idx: int, total: int
    ) -> dict[str, Any]:
        task_id_str = problem["task_id"]
        entry_point = problem["entry_point"]
        provider = "ollama" if self._use_ollama else "anthropic"
        print(f"[{idx+1}/{total}] Baseline ({provider})  {task_id_str} ({entry_point})")

        prompt = (
            "Complete the following Python function. "
            "Return ONLY the function implementation with the full def block — "
            "no explanation, no markdown fences, no extra text.\n\n"
            + problem["prompt"]
        )

        try:
            if self._use_ollama:
                code_text = await self._call_ollama(prompt)
            else:
                code_text = await self._call_anthropic(prompt)

            from benchmarks.evaluate import _strip_fences
            code_text = _strip_fences(code_text)
            # If model returned the full def block, use as-is; otherwise combine with prompt
            if code_text.lstrip().startswith("def ") or code_text.lstrip().startswith("from ") or code_text.lstrip().startswith("import "):
                full_code = code_text
            else:
                full_code = problem["prompt"] + "\n" + _indent_solution(code_text, problem["prompt"])

        except Exception as exc:
            print(f"[{idx+1}/{total}] API ERROR {task_id_str}: {exc}")
            return _error_result(problem, str(exc), mode="baseline")

        eval_r = run_solution(full_code, problem)
        status = "PASS" if eval_r["passed"] else "FAIL"
        print(f"[{idx+1}/{total}] {status:<4}  {task_id_str} (baseline/{provider})")

        return {
            "problem_id": task_id_str,
            "api_task_id": None,
            "entry_point": entry_point,
            "passed": eval_r["passed"],
            "error": eval_r["error"],
            "timeout": eval_r["timeout"],
            "mode": f"baseline_{provider}",
        }

    async def _call_ollama(self, prompt: str) -> str:
        from src.core.config import Settings
        import ollama as _ollama
        settings = Settings()
        client = _ollama.AsyncClient(host=settings.ollama_base_url)
        response = await client.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.2},
        )
        return response["message"]["content"]

    async def _call_anthropic(self, prompt: str) -> str:
        import anthropic
        from src.core.config import Settings
        settings = Settings()
        client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key or None)
        message = await client.messages.create(
            model=self.model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_task_description(problem: dict[str, Any]) -> str:
    """Format a HumanEval problem as a natural-language coding task."""
    prompt = problem["prompt"]
    entry = problem["entry_point"]
    return (
        f"Implement the following Python function exactly as specified.\n"
        f"Write it to a file called `solution.py`.\n"
        f"Do NOT write any tests — only the function implementation.\n\n"
        f"```python\n{prompt}\n```\n\n"
        f"The function is called `{entry}`. "
        f"Make sure the final file is valid, importable Python with no placeholder code."
    )


def _indent_solution(code: str, prompt: str) -> str:
    """Ensure returned code is correctly indented as a function body.

    If the LLM returned the full def block already, return as-is.
    Otherwise, indent each line by 4 spaces.
    """
    code = code.strip()
    if code.startswith("def ") or code.startswith("    "):
        return code
    # Indent as function body
    lines = code.splitlines()
    return "\n".join("    " + line for line in lines)


def _extract_code_from_agent_result(
    orch_result: dict[str, Any], entry_point: str
) -> str | None:
    """Extract Python code from an agent's raw_output when write_file was not called.

    Local Ollama models (e.g. qwen2.5-coder) sometimes output the code as plain
    text instead of using the write_file tool.  This function grabs the longest
    Python code block from the coding agent's raw response.
    """
    import re

    coding = orch_result.get("agent_results", {}).get("coding", {})
    raw = coding.get("raw_output", "") or ""

    if not raw:
        return None

    # Extract fenced ```python ... ``` blocks first
    fenced = re.findall(r"```(?:python)?\s*\n(.*?)```", raw, re.DOTALL)
    candidates = [c.strip() for c in fenced if c.strip()]

    # Also try un-fenced text starting with 'def ' or 'from ' / 'import '
    if not candidates:
        lines = raw.splitlines()
        block: list[str] = []
        for line in lines:
            stripped = line.lstrip()
            if stripped.startswith(("def ", "from ", "import ", "class ")):
                block.append(line)
            elif block:
                block.append(line)
        if block:
            candidates.append("\n".join(block).strip())

    if not candidates:
        return None

    # Pick the candidate that contains the entry_point function
    for c in candidates:
        if entry_point in c:
            return c

    # Fallback: longest candidate
    return max(candidates, key=len)


def _error_result(
    problem: dict[str, Any], error: str, mode: str = "multi_agent"
) -> dict[str, Any]:
    return {
        "problem_id": problem["task_id"],
        "api_task_id": None,
        "entry_point": problem["entry_point"],
        "passed": False,
        "error": error,
        "timeout": False,
        "mode": mode,
    }
