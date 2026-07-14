"""Rich/Click CLI for the Multi-Agent Coder system.

Commands
--------
(interactive)   — main REPL loop for submitting coding tasks
/index <repo-id> — index a configured repository snapshot
/tasks          — list recent tasks
/status         — system health check
/quit           — exit
"""

from __future__ import annotations

import asyncio
import sys
import traceback
from typing import Any

import click
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from src.core.config import Settings
from src.core.models import Task, TaskStatus
from src.core.llm import LLMProvider
from src.core.database import Database
from src.tools.registry import ToolRegistry
from src.mcp.client import MCPClientManager
from src.rag.retriever import RAGRetriever
from src.rag.repository_index import RepositoryIndexingPipeline
from src.repository.service import RepositoryService
from uuid import uuid4
from src.orchestrator.graph import Orchestrator

console = Console()

_BANNER = """
[bold blue]╔══════════════════════════════════════╗[/bold blue]
[bold blue]║      Multi-Agent Coder v0.1.0        ║[/bold blue]
[bold blue]╚══════════════════════════════════════╝[/bold blue]
[dim]5-agent AI coding system (Coding · Review · Security · Testing · Docs)[/dim]
"""

_COMMANDS = (
    "[bold cyan]/index[/bold cyan] [dim]<repo-id>[/dim] — index configured repository\n"
    "[bold cyan]/tasks[/bold cyan]         — list recent tasks\n"
    "[bold cyan]/status[/bold cyan]        — system health\n"
    "[bold cyan]/quit[/bold cyan]          — exit"
)


# ── Initialisation ────────────────────────────────────────────────────────────

class AppState:
    """Holds all initialised components for the CLI session."""

    def __init__(self) -> None:
        self.settings = Settings()
        self.llm = LLMProvider(self.settings)
        self.db = Database(self.settings)
        self.mcp = MCPClientManager(self.settings)
        self._fallback_tools = ToolRegistry(str(self.settings.workspace_dir))
        self.tools: Any = self._fallback_tools  # replaced after mcp.start()
        self.rag = RAGRetriever(self.settings, self.llm, self.db)
        self.repositories = RepositoryService(self.settings)
        self.repository_index = RepositoryIndexingPipeline(self.settings, self.llm, self.db)
        self.orchestrator: Orchestrator | None = None  # built after mcp.start()

    async def init(self) -> None:
        await self.db.init_db()
        self.settings.workspace_dir.mkdir(parents=True, exist_ok=True)

        # Start MCP servers; fall back to ToolRegistry if startup fails
        await self.mcp.start()
        if self.mcp.get_tool_names():
            self.tools = self.mcp
        else:
            self.tools = self._fallback_tools

        self.orchestrator = Orchestrator(self.settings, self.llm, self.tools, self.rag)

    async def close(self) -> None:
        await self.mcp.stop()


# ── Output helpers ────────────────────────────────────────────────────────────

def _print_banner(settings: Settings) -> None:
    console.print(_BANNER)
    provider = settings.llm_provider
    claude_status = (
        "[green]enabled[/green]" if settings.is_claude_enabled else "[dim]disabled[/dim]"
    )
    console.print(f"  Provider : [bold]{provider}[/bold]  |  Claude: {claude_status}")
    console.print(f"  Workspace: [dim]{settings.workspace_dir}[/dim]")
    console.print(f"  Commands : {_COMMANDS}\n")


def _print_result(result: dict[str, Any], label: str = "Result") -> None:
    """Render an agent/orchestrator result in the terminal."""
    status = result.get("status", "")
    color = "green" if status == "completed" else "red" if status in ("failed", "blocked") else "yellow"

    # Final output panel
    final = result.get("final_output") or result
    coding = final.get("coding") if isinstance(final, dict) else None
    if coding and "raw_output" in coding:
        console.print(Panel(
            coding["raw_output"],
            title=f"[{color}]{label}[/{color}]",
            border_style=color,
        ))

    # Deterministically observed changes
    changed_files = final.get("changed_files", []) if isinstance(final, dict) else []
    if changed_files:
        tbl = Table(title="Observed Changes", show_header=True)
        tbl.add_column("Path", style="cyan")
        tbl.add_column("Operation")
        for change in changed_files:
            tbl.add_row(change.get("path", ""), change.get("operation", ""))
        console.print(tbl)

    # Review summary
    review = final.get("review") if isinstance(final, dict) else None
    if review:
        approved = review.get("approved", True)
        sym = "[green]✓ APPROVED[/green]" if approved else "[red]✗ CHANGES REQUESTED[/red]"
        console.print(f"\nCode Review: {sym}")
        if review.get("comments"):
            rtbl = Table(title="Review Comments", show_header=True)
            rtbl.add_column("Severity", no_wrap=True)
            rtbl.add_column("File", style="cyan")
            rtbl.add_column("Comment")
            for c in review["comments"][:10]:
                sev = str(c.get("severity", "")).upper()
                sev_text = {
                    "BLOCKER": "[red]BLOCKER[/red]",
                    "MAJOR": "[yellow]MAJOR[/yellow]",
                    "MINOR": "[blue]MINOR[/blue]",
                    "NIT": "[dim]NIT[/dim]",
                }.get(sev, sev)
                rtbl.add_row(sev_text, c.get("file_path", c.get("file", "")), c.get("comment", c.get("message", "")))
            console.print(rtbl)

    # Security summary
    security = final.get("security") if isinstance(final, dict) else None
    if security:
        sec_ok = security.get("passed", True)
        sym = "[green]✓ PASSED[/green]" if sec_ok else "[red]✗ ISSUES FOUND[/red]"
        console.print(f"Security Scan: {sym}")
        if not sec_ok and security.get("findings"):
            for f in security["findings"][:5]:
                console.print(f"  [red]•[/red] [{f.get('severity', '')}] {f.get('description', '')[:80]}")

    # Test results
    testing = final.get("testing") if isinstance(final, dict) else None
    if testing:
        passed = testing.get("passed", 0)
        failed = testing.get("failed", 0)
        color = "green" if failed == 0 else "red"
        console.print(f"Tests: [{color}]{passed} passed, {failed} failed[/{color}]")

    # Cost breakdown
    agent_results = result.get("agent_results", {})
    total_cost = sum(
        r.get("total_cost_usd", 0.0)
        for r in agent_results.values()
        if isinstance(r, dict)
    )
    if total_cost > 0:
        console.print(f"\n[dim]Total API cost: ${total_cost:.4f}[/dim]")

    retry_counts = result.get("retry_counts", {})
    if retry_counts:
        console.print(f"[dim]Retries: {retry_counts}[/dim]")

    if result.get("error"):
        console.print(Panel(
            f"[red]{result['error']}[/red]",
            title="[red]Error[/red]",
            border_style="red",
        ))


def _print_tasks(tasks: list[Task]) -> None:
    if not tasks:
        console.print("[dim]No tasks found.[/dim]")
        return
    tbl = Table(title="Recent Tasks", show_header=True)
    tbl.add_column("ID", style="dim", no_wrap=True)
    tbl.add_column("Title", style="bold")
    tbl.add_column("Status")
    tbl.add_column("Created", style="dim")
    for t in tasks:
        status_color = {
            "completed": "green", "failed": "red", "blocked": "red",
            "executing": "yellow", "pending": "dim",
        }.get(t.status.value, "white")
        tbl.add_row(
            str(t.task_id)[:8] + "…",
            t.title[:50],
            f"[{status_color}]{t.status.value}[/{status_color}]",
            t.created_at.strftime("%Y-%m-%d %H:%M") if t.created_at else "",
        )
    console.print(tbl)


async def _check_status(state: AppState) -> None:
    """Run basic health checks and print results."""
    checks: dict[str, bool] = {}
    import httpx

    # Ollama
    try:
        async with httpx.AsyncClient(timeout=3) as c:
            r = await c.get(f"{state.settings.ollama_base_url}/api/tags")
            checks["ollama"] = r.status_code == 200
    except Exception:
        checks["ollama"] = False

    # Qdrant
    try:
        async with httpx.AsyncClient(timeout=3) as c:
            r = await c.get(f"{state.settings.qdrant_url}/healthz")
            checks["qdrant"] = r.status_code == 200
    except Exception:
        checks["qdrant"] = False

    # PostgreSQL
    try:
        await state.db.list_tasks(limit=1)
        checks["postgres"] = True
    except Exception:
        checks["postgres"] = False

    tbl = Table(title="System Status", show_header=True)
    tbl.add_column("Service")
    tbl.add_column("Status")
    for svc, ok in checks.items():
        sym = "[green]● online[/green]" if ok else "[red]● offline[/red]"
        tbl.add_row(svc, sym)
    console.print(tbl)


# ── Main REPL ─────────────────────────────────────────────────────────────────

async def _repl(state: AppState) -> None:
    _print_banner(state.settings)

    while True:
        try:
            console.print("[bold cyan]> What would you like me to code?[/bold cyan] [dim](press Enter twice to submit)[/dim]")
            lines: list[str] = []
            while True:
                line = input()
                if line == "" and lines and lines[-1] == "":
                    break
                lines.append(line)
            user_input = "\n".join(lines).strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_input:
            continue

        if user_input.lower() in ("/quit", "/exit", "quit", "exit", "q"):
            break

        # ── /status ───────────────────────────────────────────────────────────
        if user_input.lower() == "/status":
            await _check_status(state)
            continue

        # ── /tasks ────────────────────────────────────────────────────────────
        if user_input.lower() == "/tasks":
            tasks = await state.db.list_tasks(limit=20)
            _print_tasks(tasks)
            continue

        # ── /index <repository-id> ────────────────────────────────────────────
        if user_input.lower().startswith("/index"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2:
                console.print("[yellow]Usage: /index <repository-id>[/yellow]")
                continue
            repository_id = parts[1].strip()
            with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as p:
                t = p.add_task(f"Indexing [cyan]{repository_id}[/cyan]…")
                try:
                    repository = await state.repositories.get(repository_id)
                    worktree = await state.repositories.create_worktree(
                        repository_id, uuid4(), repository.head_commit
                    )
                    indexed = await state.repository_index.index_repository(
                        worktree.path, repository_id, repository.head_commit
                    )
                    p.update(t, description="[green]Done[/green]")
                    console.print(f"Index complete: {indexed['stats']}")
                except Exception as exc:
                    console.print(f"[red]Indexing failed:[/red] {exc}")
            continue

        # ── Coding task ───────────────────────────────────────────────────────
        task = Task(title=user_input[:60], description=user_input)
        await state.db.save_task(task)
        console.print(f"\n[dim]Task {str(task.task_id)[:8]}… created.[/dim]")

        with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as p:
            pt = p.add_task("[bold green]Running agents…[/bold green]")

            try:
                result = await state.orchestrator.run(task)
                task.status = TaskStatus(result.get("status", TaskStatus.COMPLETED.value))
                task.result = result.get("final_output")
                await state.db.save_task(task)
            except Exception as exc:
                p.update(pt, description="[red]Failed[/red]")
                console.print(f"[red]Error:[/red] {exc}")
                traceback.print_exc()
                continue

        _print_result(result, label="Result")

    console.print("\n[dim]Goodbye.[/dim]")


@click.command()
def main() -> None:
    """Multi-Agent Coder — interactive CLI."""
    try:
        state = AppState()
    except Exception as exc:
        console.print(f"[red]Initialisation failed:[/red] {exc}")
        traceback.print_exc()
        sys.exit(1)

    asyncio.run(_run(state))


async def _run(state: AppState) -> None:
    await state.init()
    try:
        await _repl(state)
    finally:
        await state.close()


if __name__ == "__main__":
    main()
