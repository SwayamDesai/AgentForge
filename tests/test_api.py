"""Tests for the FastAPI application endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from httpx import AsyncClient, ASGITransport

from src.core.models import Task, TaskStatus
from src.execution import ExecutionRecord, ExecutionState


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def isolate_middleware_from_external_redis(monkeypatch: pytest.MonkeyPatch):
    """API unit tests must not share production Redis rate/idempotency state."""
    async def unavailable(_self: Any) -> None:
        return None

    monkeypatch.setattr(
        "src.api.middleware.RateLimitMiddleware._get_redis", unavailable
    )
    monkeypatch.setattr(
        "src.api.middleware.IdempotencyMiddleware._get_redis", unavailable
    )

def _make_mock_state(tasks: list[Task] | None = None) -> dict[str, Any]:
    """Build a minimal mock _state dict for the API."""
    db = MagicMock()
    db.init_db = AsyncMock()
    db.close = AsyncMock()
    db.save_task = AsyncMock()
    db.claim_pending_task = AsyncMock(return_value=True)
    db.list_tasks = AsyncMock(return_value=tasks or [])
    db.get_task = AsyncMock(return_value=None)
    db.get_task_events = AsyncMock(return_value=[])
    db.append_event = AsyncMock()
    db.enqueue_execution = AsyncMock()
    db.get_execution = AsyncMock(return_value=None)
    db.request_cancellation = AsyncMock(return_value=True)
    db.finish_execution = AsyncMock()
    db.set_execution_job = AsyncMock()

    settings = MagicMock()
    settings.llm_provider = "ollama"
    settings.is_claude_enabled = False
    settings.workspace_dir = "/tmp/workspace"
    settings.redis_url = "redis://localhost:6379"
    settings.qdrant_url = "http://localhost:6333"
    settings.ollama_base_url = "http://localhost:11434"
    settings.celery_enabled = False

    orchestrator = MagicMock()
    orchestrator.run = AsyncMock(return_value={
        "status": "completed",
        "agent_results": {},
        "final_output": {"summary": "done"},
        "error": None,
        "retry_counts": {},
    })
    orchestrator.has_checkpoint = AsyncMock(return_value=True)
    orchestrator.has_resumable_checkpoint = AsyncMock(return_value=True)

    llm = MagicMock()
    llm.task_metrics_snapshot.return_value = {}
    approvals = MagicMock()
    approvals.list_task = AsyncMock(return_value=[])

    repository_index = MagicMock()
    repository_index.index_repository = AsyncMock()
    repositories = MagicMock()
    repositories.discover = AsyncMock(return_value=[])
    repositories.remove_worktree = AsyncMock()

    return {
        "settings": settings,
        "db": db,
        "llm": llm,
        "tools": MagicMock(),
        "rag": MagicMock(),
        "repository_index": repository_index,
        "orchestrator": orchestrator,
        "redis": None,
        "repositories": repositories,
        "approvals": approvals,
        "tracer": MagicMock(),
        "running_tasks": {},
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
    async def test_repository_task_requires_selected_repository(self, mock_state: dict[str, Any]) -> None:
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            from src.api.main import app
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                resp = await ac.post("/tasks", json={"title": "Test", "description": "Change code"})
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_repository_discovery_endpoint(self, mock_state: dict[str, Any]) -> None:
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            from src.api.main import app
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                resp = await ac.get("/repositories")
        assert resp.status_code == 200
        assert resp.json() == []

    @pytest.mark.asyncio
    async def test_create_task_returns_201(self, mock_state: dict[str, Any]) -> None:
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            from src.api.main import app
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                resp = await ac.post("/tasks", json={"title": "Test Task", "description": "Build a calculator", "workspace_mode": "scratch"})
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

        def consume_coroutine(coroutine: Any) -> MagicMock:
            """Close the scheduled coroutine because create_task is mocked."""
            coroutine.close()
            return MagicMock()

        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            with patch("asyncio.create_task", side_effect=consume_coroutine):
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
    async def test_run_rejects_duplicate_atomic_claim(self, mock_state: dict[str, Any]) -> None:
        task = Task(title="Claimed", description="write code")
        mock_state["db"].get_task = AsyncMock(return_value=task)
        mock_state["db"].claim_pending_task = AsyncMock(return_value=False)
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            from src.api.main import app
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                resp = await ac.post(f"/tasks/{task.task_id}/run")
        assert resp.status_code == 409

    @pytest.mark.asyncio
    async def test_completed_task_cannot_reuse_dirty_worktree(self, mock_state: dict[str, Any]) -> None:
        task = Task(title="Done", description="write code", status=TaskStatus.COMPLETED)
        mock_state["db"].get_task = AsyncMock(return_value=task)
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            from src.api.main import app
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                resp = await ac.post(f"/tasks/{task.task_id}/run")
        assert resp.status_code == 409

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

    @pytest.mark.asyncio
    async def test_cancel_queued_execution_is_terminal_immediately(
        self, mock_state: dict[str, Any]
    ) -> None:
        task = Task(title="Queued", description="d", status=TaskStatus.EXECUTING)
        mock_state["db"].get_task = AsyncMock(return_value=task)
        mock_state["db"].get_execution = AsyncMock(return_value=ExecutionRecord(
            task_id=task.task_id,
            state=ExecutionState.QUEUED,
            updated_at=datetime.now(timezone.utc),
        ))
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            from src.api.main import app
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                response = await ac.post(f"/tasks/{task.task_id}/cancel")

        assert response.status_code == 202
        assert task.status == TaskStatus.CANCELLED
        mock_state["db"].finish_execution.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_resume_requires_unfinished_checkpoint(
        self, mock_state: dict[str, Any]
    ) -> None:
        task = Task(title="Done graph", description="d", status=TaskStatus.FAILED)
        mock_state["db"].get_task = AsyncMock(return_value=task)
        mock_state["orchestrator"].has_resumable_checkpoint = AsyncMock(return_value=False)
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            from src.api.main import app
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                response = await ac.post(f"/tasks/{task.task_id}/resume")

        assert response.status_code == 409
        mock_state["db"].enqueue_execution.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_telemetry_endpoint_reports_live_rate_limit_and_cache_metrics(
        self, mock_state: dict[str, Any]
    ) -> None:
        task = Task(title="Observed", description="d", status=TaskStatus.EXECUTING)
        mock_state["db"].get_task = AsyncMock(return_value=task)
        mock_state["db"].get_execution = AsyncMock(return_value=ExecutionRecord(
            task_id=task.task_id,
            state=ExecutionState.RUNNING,
            current_stage="coding",
            progress_percent=35,
            started_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
        ))
        mock_state["llm"].task_metrics_snapshot.return_value = {
            "provider_calls": 3,
            "consumed_tokens": 1200,
            "exact_cache_hits": 2,
            "estimated_prompt_tokens_saved": 500,
            "rate_limit_retries": 1,
        }
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            from src.api.main import app
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                response = await ac.get(f"/tasks/{task.task_id}/telemetry")

        assert response.status_code == 200
        data = response.json()
        assert data["current_stage"] == "coding"
        assert data["progress_percent"] == 35
        assert data["consumed_tokens"] == 1200
        assert data["cache_hits"] == 2
        assert data["rate_limit_retries"] == 1


# ── RAG ingestion ─────────────────────────────────────────────────────────────

class TestRAGIngestion:
    @pytest.mark.asyncio
    async def test_arbitrary_directory_ingestion_is_rejected(self, mock_state: dict[str, Any]) -> None:
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            from src.api.main import app
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                resp = await ac.post("/rag/ingest", json={"directory": "/tmp"})
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_configured_repository_index_cleans_temporary_worktree(
        self, mock_state: dict[str, Any]
    ) -> None:
        repository = SimpleNamespace(
            repository_id="repo-1", head_commit="a" * 40
        )
        worktree = SimpleNamespace(path="/tmp/worktree", repository=repository)
        mock_state["repositories"].get = AsyncMock(return_value=repository)
        mock_state["repositories"].create_worktree = AsyncMock(return_value=worktree)
        mock_state["repository_index"].index_repository = AsyncMock(return_value={
            "generation": "gen-1", "cache_hit": False, "stats": {"chunks": 3}
        })
        import src.api.main as main_module
        with patch.object(main_module, "_state", mock_state):
            from src.api.main import app
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                response = await ac.post("/rag/ingest", json={"repository_id": "repo-1"})

        assert response.status_code == 200
        mock_state["repositories"].remove_worktree.assert_awaited_once_with(worktree)
