"""Run a UI task through the full multi-agent pipeline with Playwright testing."""

import asyncio
import json
import subprocess
import time
from pathlib import Path

PORT = 8082


def _task_description(url: str) -> str:
    return f"""
Build a simple Todo web app and test it in the browser.

## Step 1 — Write index.html
Use write_file to create `index.html` with:
- A <h1> heading "Todo App"
- A text input with id="todo-input" and an "Add" button
- An unordered list with id="todo-list" for todo items
- Dark background (#1a1a2e), white card, clean CSS (all inline in <style>)
- JavaScript: clicking Add appends a new <li>; clicking a todo toggles strikethrough

Do NOT write a Python script — only index.html.

## Step 2 — Test in browser (server is already running at {url})
Use these tools in order:
1. navigate  →  url="{url}"
2. screenshot  →  output_path="ui_initial.png"
"""


async def main() -> None:
    from src.core.config import Settings
    from src.core.llm import LLMProvider
    from src.mcp.client import MCPClientManager
    from src.tools.registry import ToolRegistry
    from src.rag.retriever import RAGRetriever
    from src.orchestrator.graph import Orchestrator
    from src.core.models import Task

    settings = Settings()
    settings.workspace_dir.mkdir(parents=True, exist_ok=True)

    # Create task first to get a stable task_id for the server root
    task = Task(title="Todo Web App with UI Testing", description="placeholder")
    task_dir = settings.workspace_dir / str(task.task_id)
    task_dir.mkdir(parents=True, exist_ok=True)

    # Start HTTP server serving the task directory BEFORE the orchestrator runs
    url = f"http://localhost:{PORT}"
    server = subprocess.Popen(
        ["python", "-m", "http.server", str(PORT)],
        cwd=str(task_dir),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(1)
    print(f"HTTP server started at {url}  (serving {task_dir})")

    try:
        llm = LLMProvider(settings)
        mcp = MCPClientManager(settings)
        await mcp.start()

        tools = mcp if mcp.get_tool_names() else ToolRegistry(str(settings.workspace_dir))
        rag = RAGRetriever(settings, llm)

        orchestrator = Orchestrator(settings, llm, tools, rag)
        # Use Claude for reliable HTML writing + Playwright tool execution
        orchestrator.coding_agent.model_preference = "cloud"

        # Rebuild task with real description and same task_id
        task = Task(
            task_id=task.task_id,
            title="Todo Web App with UI Testing",
            description=_task_description(url),
        )
        print(f"Task ID: {task.task_id}")
        print("Running multi-agent pipeline...\n")

        result = await orchestrator.run(task)

        print("\n" + "=" * 60)
        print("RESULT")
        print("=" * 60)
        print(f"Status: {result['status']}")

        coding = result.get("agent_results", {}).get("coding", {})
        files = coding.get("files_created", [])
        if files:
            print(f"Files created: {[f.get('path') for f in files]}")

        summary = coding.get("summary", "")
        if summary:
            print(f"\nSummary: {summary[:300]}")

        screenshots = list(task_dir.glob("*.png"))
        if screenshots:
            print(f"\nScreenshots: {[p.name for p in screenshots]}")
            print(f"View at: {task_dir}")
        else:
            print("\nNo screenshots captured.")

        await mcp.stop()

        out = task_dir / "result.json"
        out.write_text(json.dumps(result, indent=2, default=str))
        print(f"\nFull result: {out}")

    finally:
        server.terminate()
        print("HTTP server stopped.")


if __name__ == "__main__":
    asyncio.run(main())
