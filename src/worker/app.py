"""Celery application factory.

The Celery app uses Redis as both broker and result backend (separate DB
indices from the main application Redis to avoid key collisions):
    DB 0  — main app (pub/sub, rate-limiting, idempotency)
    DB 1  — Celery broker (task queue)
    DB 2  — Celery result backend

Start the worker with:
    uv run celery -A src.worker.app worker --loglevel=info --concurrency=2
"""

from __future__ import annotations

from celery import Celery

from src.core.config import Settings

_settings = Settings()

celery_app = Celery(
    "multi_agent_coder",
    broker=_settings.celery_broker_url,
    backend=_settings.celery_result_backend,
    include=["src.worker.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
    # One task at a time per worker process — orchestrator runs are long and heavy.
    worker_prefetch_multiplier=1,
    # Re-queue the task if the worker crashes mid-execution.
    task_acks_late=True,
    # Keep results for 1 hour (enough to poll from the UI).
    result_expires=3600,
)
