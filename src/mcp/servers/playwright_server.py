"""Playwright MCP server — browser automation tools for UI testing.

Run as a subprocess via stdio transport:
    python -m src.mcp.servers.playwright_server /path/to/workspace

Requires: pip install playwright && playwright install chromium

Exposes tools:
    navigate, screenshot, click, fill_input, get_text, evaluate_js,
    wait_for_selector, get_page_title, run_playwright_test
"""

from __future__ import annotations

import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from src.execution import DockerCommandExecutor

mcp = FastMCP("playwright")

_workspace: Path = Path("./workspace").resolve()
_browser: object | None = None
_page: object | None = None
_executor: DockerCommandExecutor | None = None


# ── Browser lifecycle ─────────────────────────────────────────────────────────

async def _get_page() -> object:
    """Lazily launch a Chromium browser and return the active page."""
    global _browser, _page
    if _page is not None:
        return _page
    from playwright.async_api import async_playwright
    _pw = await async_playwright().__aenter__()
    _browser = await _pw.chromium.launch(headless=True)
    _page = await _browser.new_page()  # type: ignore[union-attr]
    return _page


# ── Tools ─────────────────────────────────────────────────────────────────────

@mcp.tool()
async def navigate(url: str) -> str:
    """Navigate the browser to a URL and return the page title.

    Args:
        url: Full URL to navigate to, e.g. 'http://localhost:3000'.
    """
    page = await _get_page()
    await page.goto(url, wait_until="networkidle")  # type: ignore[union-attr]
    title = await page.title()  # type: ignore[union-attr]
    return f"Navigated to {url} — title: '{title}'"


@mcp.tool()
async def screenshot(output_path: str = "screenshot.png") -> str:
    """Take a screenshot of the current page and save it to the workspace.

    Args:
        output_path: File path relative to workspace root (default: screenshot.png).
    """
    page = await _get_page()
    dest = (_workspace / output_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    await page.screenshot(path=str(dest), full_page=True)  # type: ignore[union-attr]
    return f"Screenshot saved to {output_path} ({dest.stat().st_size} bytes)"


@mcp.tool()
async def click(selector: str) -> str:
    """Click an element on the current page.

    Args:
        selector: CSS selector or text selector, e.g. 'button#submit' or 'text=Login'.
    """
    page = await _get_page()
    await page.click(selector)  # type: ignore[union-attr]
    return f"Clicked '{selector}'"


@mcp.tool()
async def fill_input(selector: str, value: str) -> str:
    """Fill a form input with a value.

    Args:
        selector: CSS selector for the input element.
        value: Value to type into the input.
    """
    page = await _get_page()
    await page.fill(selector, value)  # type: ignore[union-attr]
    return f"Filled '{selector}' with '{value}'"


@mcp.tool()
async def get_text(selector: str) -> str:
    """Get the visible text content of an element.

    Args:
        selector: CSS selector for the element.
    """
    page = await _get_page()
    element = await page.query_selector(selector)  # type: ignore[union-attr]
    if element is None:
        return f"Element not found: {selector}"
    text = await element.text_content()
    return text or ""


@mcp.tool()
async def evaluate_js(script: str) -> str:
    """Execute JavaScript in the browser context and return the result.

    Args:
        script: JavaScript expression to evaluate, e.g. 'document.title'.
    """
    page = await _get_page()
    result = await page.evaluate(script)  # type: ignore[union-attr]
    return str(result)


@mcp.tool()
async def wait_for_selector(selector: str, timeout_ms: int = 5000) -> str:
    """Wait for an element matching the selector to appear.

    Args:
        selector: CSS selector to wait for.
        timeout_ms: Maximum wait time in milliseconds (default: 5000).
    """
    page = await _get_page()
    await page.wait_for_selector(selector, timeout=timeout_ms)  # type: ignore[union-attr]
    return f"Selector '{selector}' appeared"


@mcp.tool()
async def get_page_title() -> str:
    """Return the title of the current page."""
    page = await _get_page()
    return await page.title()  # type: ignore[union-attr]


@mcp.tool()
def run_playwright_test(test_file: str) -> dict[str, object]:
    """Run a Playwright Python test file and return pass/fail + output.

    Args:
        test_file: Path to the test file relative to the workspace root.
    """
    test_path = (_workspace / test_file).resolve()
    try:
        relative_test_path = test_path.relative_to(_workspace)
    except ValueError:
        return {"passed": False, "output": "Test file is outside the workspace"}
    if not test_path.is_file():
        return {"passed": False, "output": f"Test file not found: {test_file}"}
    if _executor is None:
        return {"passed": False, "output": "Container executor is not initialized"}
    result = _executor.execute(
        f"python -m pytest {relative_test_path.as_posix()} -v --tb=short",
        timeout=120,
    )
    return {
        "passed": result.success,
        "return_code": result.exit_code,
        "stdout": result.stdout[-4000:],
        "stderr": result.stderr[-2000:],
        "timed_out": result.timed_out,
        "backend": result.backend,
    }


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) > 1:
        _workspace = Path(sys.argv[1]).resolve()
    _executor = DockerCommandExecutor(_workspace)
    mcp.run(transport="stdio")
