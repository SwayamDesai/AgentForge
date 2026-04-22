"""PostgreSQL database layer using SQLAlchemy async.

Tables
------
tasks             — persisted Task records
task_events       — append-only event store (EVENT SOURCING)
agent_executions  — per-agent execution logs for observability
file_hashes       — RAG deduplication (BLOOM FILTER concept)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

import structlog
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PG_UUID
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from src.core.config import Settings
from src.core.models import AgentType, Task, TaskEvent, TaskStatus

logger = structlog.get_logger(__name__)


# ── SQLAlchemy ORM models ─────────────────────────────────────────────────────

class Base(DeclarativeBase):
    pass


class TaskRow(Base):
    __tablename__ = "tasks"

    id = Column(PG_UUID(as_uuid=True), primary_key=True)
    title = Column(Text, nullable=False)
    description = Column(Text, nullable=False)
    status = Column(String(32), nullable=False, default="pending")
    created_at = Column(DateTime(timezone=True), nullable=False)
    updated_at = Column(DateTime(timezone=True), nullable=True)
    parent_task_id = Column(PG_UUID(as_uuid=True), nullable=True)
    assigned_agent = Column(String(32), nullable=True)
    result = Column(JSONB, nullable=True)
    error = Column(Text, nullable=True)
    retry_count = Column(Integer, nullable=False, default=0)
    metadata_ = Column("metadata", JSONB, nullable=False, default=dict)


class TaskEventRow(Base):
    __tablename__ = "task_events"

    id = Column(PG_UUID(as_uuid=True), primary_key=True)
    task_id = Column(PG_UUID(as_uuid=True), nullable=False, index=True)
    event_type = Column(String(64), nullable=False)
    agent_type = Column(String(32), nullable=True)
    data = Column(JSONB, nullable=False, default=dict)
    timestamp = Column(DateTime(timezone=True), nullable=False)


class AgentExecutionRow(Base):
    __tablename__ = "agent_executions"

    id = Column(PG_UUID(as_uuid=True), primary_key=True)
    task_id = Column(PG_UUID(as_uuid=True), nullable=False, index=True)
    agent_type = Column(String(32), nullable=False)
    started_at = Column(DateTime(timezone=True), nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    model_used = Column(String(64), nullable=True)
    input_tokens = Column(Integer, nullable=True)
    output_tokens = Column(Integer, nullable=True)
    cost_usd = Column(Float, nullable=True)
    success = Column(Boolean, nullable=False, default=False)
    output = Column(JSONB, nullable=True)
    error = Column(Text, nullable=True)


class FileHashRow(Base):
    __tablename__ = "file_hashes"

    file_path = Column(Text, primary_key=True)
    content_hash = Column(String(64), nullable=False)
    last_indexed_at = Column(DateTime(timezone=True), nullable=False)


# ── Database manager ──────────────────────────────────────────────────────────

class Database:
    """Async PostgreSQL database manager."""

    def __init__(self, settings: Settings) -> None:
        self.engine = create_async_engine(
            settings.postgres_url,
            echo=False,
            pool_size=10,
            max_overflow=20,
        )
        self.session_factory = async_sessionmaker(
            self.engine,
            expire_on_commit=False,
            class_=AsyncSession,
        )

    async def init_db(self) -> None:
        """Create all tables if they do not exist (idempotent)."""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("database_initialized")

    async def close(self) -> None:
        await self.engine.dispose()

    # ── Task CRUD ─────────────────────────────────────────────────────────────

    async def save_task(self, task: Task) -> None:
        """Insert or update a task record."""
        async with self.session_factory() as session:
            async with session.begin():
                row = await session.get(TaskRow, task.task_id)
                if row is None:
                    row = TaskRow(id=task.task_id)
                    session.add(row)
                row.title = task.title
                row.description = task.description
                row.status = task.status.value if hasattr(task.status, "value") else task.status
                row.created_at = task.created_at
                row.updated_at = task.updated_at or datetime.now(timezone.utc)
                row.parent_task_id = task.parent_task_id
                row.assigned_agent = task.assigned_agent.value if task.assigned_agent else None
                row.result = task.result
                row.error = task.error
                row.retry_count = task.retry_count
                row.metadata_ = task.metadata
        logger.debug("task_saved", task_id=str(task.task_id))

    async def get_task(self, task_id: UUID) -> Task | None:
        """Fetch a task by ID, returning None if not found."""
        async with self.session_factory() as session:
            row = await session.get(TaskRow, task_id)
            if row is None:
                return None
            return self._row_to_task(row)

    async def list_tasks(self, skip: int = 0, limit: int = 50) -> list[Task]:
        """Return tasks ordered by created_at descending."""
        from sqlalchemy import select
        async with self.session_factory() as session:
            result = await session.execute(
                select(TaskRow)
                .order_by(TaskRow.created_at.desc())
                .offset(skip)
                .limit(limit)
            )
            return [self._row_to_task(r) for r in result.scalars()]

    @staticmethod
    def _row_to_task(row: TaskRow) -> Task:
        return Task(
            task_id=row.id,
            title=row.title,
            description=row.description,
            status=TaskStatus(row.status),
            created_at=row.created_at,
            updated_at=row.updated_at,
            parent_task_id=row.parent_task_id,
            assigned_agent=AgentType(row.assigned_agent) if row.assigned_agent else None,
            result=row.result,
            error=row.error,
            retry_count=row.retry_count,
            metadata=row.metadata_ or {},
        )

    # ── Event Sourcing ────────────────────────────────────────────────────────

    async def append_event(
        self,
        task_id: UUID,
        event_type: str,
        agent_type: AgentType | None,
        data: dict[str, Any],
    ) -> TaskEvent:
        """Append an immutable event to the event store (write-ahead log)."""
        from uuid import uuid4
        event = TaskEvent(
            task_id=task_id,
            event_type=event_type,
            agent_type=agent_type,
            data=data,
        )
        async with self.session_factory() as session:
            async with session.begin():
                row = TaskEventRow(
                    id=event.event_id,
                    task_id=task_id,
                    event_type=event_type,
                    agent_type=agent_type.value if agent_type else None,
                    data=data,
                    timestamp=event.timestamp,
                )
                session.add(row)
        logger.debug("event_appended", task_id=str(task_id), event_type=event_type)
        return event

    async def get_task_events(self, task_id: UUID) -> list[TaskEvent]:
        """Replay all events for a task in chronological order."""
        from sqlalchemy import select
        async with self.session_factory() as session:
            result = await session.execute(
                select(TaskEventRow)
                .where(TaskEventRow.task_id == task_id)
                .order_by(TaskEventRow.timestamp.asc())
            )
            events = []
            for row in result.scalars():
                events.append(TaskEvent(
                    event_id=row.id,
                    task_id=row.task_id,
                    event_type=row.event_type,
                    agent_type=AgentType(row.agent_type) if row.agent_type else None,
                    data=row.data or {},
                    timestamp=row.timestamp,
                ))
            return events

    # ── Agent Execution Log ───────────────────────────────────────────────────

    async def save_execution(
        self,
        task_id: UUID,
        agent_type: AgentType,
        started_at: datetime,
        completed_at: datetime | None,
        model_used: str | None,
        input_tokens: int | None,
        output_tokens: int | None,
        cost_usd: float | None,
        success: bool,
        output: dict[str, Any] | None,
        error: str | None,
    ) -> None:
        """Record an agent execution for observability."""
        from uuid import uuid4
        async with self.session_factory() as session:
            async with session.begin():
                row = AgentExecutionRow(
                    id=uuid4(),
                    task_id=task_id,
                    agent_type=agent_type.value,
                    started_at=started_at,
                    completed_at=completed_at,
                    model_used=model_used,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_usd=cost_usd,
                    success=success,
                    output=output,
                    error=error,
                )
                session.add(row)

    # ── File Hashes (RAG dedup) ───────────────────────────────────────────────

    async def get_file_hash(self, file_path: str) -> str | None:
        """Return the stored SHA-256 hash for a file path, or None."""
        async with self.session_factory() as session:
            row = await session.get(FileHashRow, file_path)
            return row.content_hash if row else None

    async def save_file_hash(self, file_path: str, content_hash: str) -> None:
        """Upsert the content hash for a file path."""
        async with self.session_factory() as session:
            async with session.begin():
                row = await session.get(FileHashRow, file_path)
                if row is None:
                    row = FileHashRow(file_path=file_path)
                    session.add(row)
                row.content_hash = content_hash
                row.last_indexed_at = datetime.now(timezone.utc)
