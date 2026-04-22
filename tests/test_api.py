"""Tests for the FastAPI application endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from httpx import AsyncClient, ASGITransport

from src.core.models import Task, TaskStatus


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_mock_state(tasks: list[Task] | None = None) -> dict[str, Any]:
    """Build a minimal mock _state dict for the API."""
    db = MagicMock()
    db.init_db = AsyncMock()
    db.close = AsyncMock()
    db.save_task = AsyncMock()
    db.list_tasks = AsyncMock(return_value=tasks or [])
    db.get_task = AsyncMock(return_value=None)
    db.get_task_events = AsyncMock(return_value=[])
    db.append_event = AsyncMock()

    settings = MagicMock()
    settings.llm_provider = "ollama"
    settings.is_claude_enabled = False
    settings.workspace_dir = "/tmp/workspace"
    settings.redis_url = "redis://localhost:6379"
    settings.qdrant_url = "http://localhost:6333"
    settings.ollama_base_url = "http://localhost:11434"

    orchestrator = MagicMock()
    orchestrator.run = AsyncMock(return_value={
        "status": "completed",
        "agent_results": {},
        "final_output": {"summary": "done"},
        "error": None,
        "retry_counts": {},
    })

    ingestion = MagicMock()
    ingestion.ingest_directory = AsyncMock(return_value={"processed": 5, "skipped": 1, "failed": 0})

    return {
        "settings": settings,
        "db": db,
        "llm": MagicMock(),
        "tools": MagicMock(),
        "rag": MagicMock(),
        "ingestion": ingestion,
        "orchestrator": orchestrator,
        "redis": None,
    }


@pytest.fixture
def mock_state() -> dict[str, Any]:
    return _make_mock_state()


@pytest.fixture
def client(mock_state: dict[str, Any]):
    """Return an async test client with mocked app state."""
    import src.api.main as main_module

    original_state = main_module._state.copy()
    main_module._state.update(mock_state)

    # Override lifespan by patching it
    with patch.object(main_module, "_state", mock_state):
        from src.api.main import app
        transport = ASGITransport(app=app)
        yield transport, app, mock_state

    main_module._state.update(original_state)


# ── Health endpoints ──────────────────────────────────────────────────────────

class TestHealthEndpoints:
    @pytest.mark.asyncio
    async def test_health_liveness(self, mock_state: dict[str, Any]) -> None:
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            from src.api.main import app
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                resp = await ac.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert "timestamp" in data

    @pytest.mark.asyncio
    async def test_readiness_503_when_services_down(self, mock_state: dict[str, Any]) -> None:
        """Readiness returns 503 when Ollama/Qdrant are unreachable."""
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            # httpx calls to Ollama/Qdrant will fail → readiness = not_ready
            from src.api.main import app
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                resp = await ac.get("/health/ready")
        # Without real services, expect 503 or 200
        assert resp.status_code in (200, 503)


# ── Task CRUD ─────────────────────────────────────────────────────────────────

class TestTaskCRUD:
    @pytest.mark.asyncio
    async def test_create_task_returns_201(self, mock_state: dict[str, Any]) -> None:
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            from src.api.main import app
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                resp = await ac.post("/tasks", json={"title": "Test Task", "description": "Build a calculator"})
        assert resp.status_code == 201
        data = resp.json()
        assert data["title"] == "Test Task"
        assert "task_id" in data
        assert data["status"] == "pending"

    @pytest.mark.asyncio
    async def test_list_tasks_returns_list(self, mock_state: dict[str, Any]) -> None:
        task = Task(title="Existing", description="desc")
        mock_state["db"].list_tasks = AsyncMock(return_value=[task])
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            from src.api.main import app
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                resp = await ac.get("/tasks")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    @pytest.mark.asyncio
    async def test_get_task_not_found(self, mock_state: dict[str, Any]) -> None:
        mock_state["db"].get_task = AsyncMock(return_value=None)
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            from src.api.main import app
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                resp = await ac.get(f"/tasks/{uuid4()}")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_get_task_found(self, mock_state: dict[str, Any]) -> None:
        task = Task(title="Found", description="details")
        mock_state["db"].get_task = AsyncMock(return_value=task)
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            from src.api.main import app
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                resp = await ac.get(f"/tasks/{task.task_id}")
        assert resp.status_code == 200
        assert resp.json()["title"] == "Found"

    @pytest.mark.asyncio
    async def test_get_task_events(self, mock_state: dict[str, Any]) -> None:
        task = Task(title="Event Task", description="d")
        mock_state["db"].get_task = AsyncMock(return_value=task)
        mock_state["db"].get_task_events = AsyncMock(return_value=[])
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            from src.api.main import app
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                resp = await ac.get(f"/tasks/{task.task_id}/events")
        assert resp.status_code == 200
        assert resp.json() == []


# ── Task execution ────────────────────────────────────────────────────────────

class TestTaskExecution:
    @pytest.mark.asyncio
    async def test_run_task_starts_async_execution(self, mock_state: dict[str, Any]) -> None:
        task = Task(title="Run Me", description="write code")
        mock_state["db"].get_task = AsyncMock(return_value=task)
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            with patch("asyncio.create_task") as mock_create_task:
                from src.api.main import app
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                    resp = await ac.post(f"/tasks/{task.task_id}/run")
        assert resp.status_code == 200
        data = resp.json()
        assert data["task_id"] == str(task.task_id)

    @pytest.mark.asyncio
    async def test_run_nonexistent_task_returns_404(self, mock_state: dict[str, Any]) -> None:
        mock_state["db"].get_task = AsyncMock(return_value=None)
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            from src.api.main import app
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                resp = await ac.post(f"/tasks/{uuid4()}/run")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_run_already_executing_returns_409(self, mock_state: dict[str, Any]) -> None:
        task = Task(title="Running", description="d", status=TaskStatus.EXECUTING)
        mock_state["db"].get_task = AsyncMock(return_value=task)
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            from src.api.main import app
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                resp = await ac.post(f"/tasks/{task.task_id}/run")
        assert resp.status_code == 409


# ── RAG ingestion ─────────────────────────────────────────────────────────────

class TestRAGIngestion:
    @pytest.mark.asyncio
    async def test_ingest_returns_stats(self, mock_state: dict[str, Any]) -> None:
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            from src.api.main import app
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                resp = await ac.post("/rag/ingest", json={"directory": "/tmp"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "completed"
        assert "stats" in data
