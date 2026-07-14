"""Run a small paired multi-agent vs single-agent coding evaluation."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks.agent_eval_runner import PairedAgentEvaluator
from benchmarks.repository_suite import load_repository_tasks, manifest_hash
from src.agents.coding import CodingAgent
from src.core.config import Settings
from src.core.llm import LLMProvider
from src.core.model_routing import ModelRole
from src.evaluation.scoring import build_report
from src.mcp.client import MCPClientManager
from src.orchestrator.graph import Orchestrator
from src.rag.retriever import RAGRetriever
from src.tools.registry import ToolRegistry


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paired, tool-backed agent evaluation."
    )
    parser.add_argument("--n", type=int, default=None, choices=range(1, 51), metavar="1..50")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument(
        "--cooldown", type=float, default=5.0,
        help="Base pause between trials; doubled after a rate-limit retry (default: 5s).",
    )
    parser.add_argument("--out", default="benchmarks/results")
    return parser.parse_args()


async def main() -> None:
    args = _args()
    settings = Settings()
    settings.workspace_dir.mkdir(parents=True, exist_ok=True)
    llm = LLMProvider(settings)
    mcp = MCPClientManager(settings)
    await mcp.start()
    fallback = ToolRegistry(str(settings.workspace_dir))
    tools: Any = mcp if mcp.get_tool_names() else fallback
    rag = RAGRetriever(settings, llm)
    orchestrator = Orchestrator(settings, llm, tools, rag, memory_service=None)
    coding_agent = CodingAgent(llm, tools, rag)
    count = args.n or 10
    problems = load_repository_tasks(n=count, offset=args.offset)
    if not problems:
        raise ValueError("No evaluation tasks matched the requested range")
    total_trials = len(problems) * 2
    tracker = ProgressTracker(Path(args.out) / "agent_evaluation_progress.json", total_trials)
    evaluator = PairedAgentEvaluator(
        settings=settings, llm=llm, orchestrator=orchestrator,
        coding_agent=coding_agent, cooldown_seconds=args.cooldown,
        progress_callback=tracker.update,
        tool_provider=tools,
    )
    heartbeat = asyncio.create_task(tracker.heartbeat())
    succeeded = False
    try:
        trials = await evaluator.run(problems)
        succeeded = True
    finally:
        tracker.finished = True
        tracker.status = "completed" if succeeded else "failed"
        heartbeat.cancel()
        await asyncio.gather(heartbeat, return_exceptions=True)
        tracker._publish()
        await mcp.stop()

    routes = {
        role.value: [f"{item.provider.value}:{item.model}" for item in llm.router.route(role).candidates]
        for role in (ModelRole.PLANNING, ModelRole.CODING, ModelRole.REPAIR, ModelRole.REVIEW, ModelRole.SECURITY)
    }
    config = {
        "provider": settings.llm_provider,
        "routes": routes,
        "token_budget": settings.llm_task_token_budget,
        "max_retries": settings.max_agent_retries,
        "tool_budgets": {
            "calls": settings.tool_max_calls_per_agent,
            "writes": settings.tool_max_writes_per_agent,
            "commands": settings.tool_max_commands_per_agent,
        },
        "task_ids": [item["task_id"] for item in problems],
        "cooldown_seconds": args.cooldown,
        "concurrency": 1,
        "memory_enabled_for_evaluation": False,
        "suite": "repository",
        "manifest_hash": manifest_hash(),
    }
    report = build_report(
        trials,
        suite_name="python-repository-changes-v1",
        git_commit=_git_sha(),
        config_fingerprint=hashlib.sha256(
            json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        model_routes=routes,
    )
    report.notes.append(
        "Memory is disabled for both variants so this smoke test isolates lifecycle orchestration."
    )
    report.notes.append(
        "Consumed tokens include failed and retried provider attempts, so they may exceed input plus output tokens."
    )
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = output_dir / f"agent_evaluation_{timestamp}.json"
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    _print_summary(report, path)


class ProgressTracker:
    """Console + JSON tracker with an evidence-based rolling ETA."""

    def __init__(self, path: Path, total: int) -> None:
        self.path = path
        self.total = total
        self.completed = 0
        self.current_task: str | None = None
        self.current_variant: str | None = None
        self.started = time.monotonic()
        self.finished = False
        self.status = "running"

    async def update(self, event: dict[str, Any]) -> None:
        self.current_task = event.get("task_id")
        self.current_variant = event.get("variant")
        if event.get("event") == "trial_completed":
            self.completed += 1
        self._publish()

    async def heartbeat(self) -> None:
        while not self.finished:
            await asyncio.sleep(15)
            self._publish()

    def _publish(self) -> None:
        elapsed = max(0.0, time.monotonic() - self.started)
        remaining = self.total - self.completed
        eta = (elapsed / self.completed * remaining) if self.completed else None
        payload = {
            "status": self.status,
            "completed_trials": self.completed,
            "total_trials": self.total,
            "progress_percent": round(self.completed / self.total * 100, 1),
            "current_task": self.current_task,
            "current_variant": self.current_variant,
            "elapsed_seconds": round(elapsed, 1),
            "estimated_seconds_remaining": round(eta, 1) if eta is not None else None,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(self.path)
        eta_text = _duration(eta) if eta is not None else "estimating"
        print(
            f"[tracker] {self.completed}/{self.total} ({payload['progress_percent']:.1f}%) "
            f"current={self.current_task}/{self.current_variant} "
            f"elapsed={_duration(elapsed)} ETA={eta_text}",
            flush=True,
        )


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "estimating"
    total = max(0, int(seconds))
    return f"{total // 60}m {total % 60:02d}s"


def _git_sha() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=False, capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _print_summary(report: Any, path: Path) -> None:
    print("\nPaired agent evaluation")
    for variant, metrics in report.aggregates.items():
        print(
            f"  {variant.value:12} success={metrics.task_success_rate:.1%} "
            f"artifact_pass={metrics.artifact_pass_rate:.1%} "
            f"tokens={metrics.total_consumed_tokens} p50={metrics.p50_latency_ms:.0f}ms "
            f"tool_success={metrics.tool_success_rate:.1%}"
        )
    print(f"  paired delta  {report.paired_success_delta:+.1%}")
    print(f"  report        {path}")


if __name__ == "__main__":
    asyncio.run(main())
