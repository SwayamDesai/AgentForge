"""PostgreSQL database layer using SQLAlchemy async.

Tables
------
tasks             — persisted Task records
task_events       — append-only event store (EVENT SOURCING)
agent_executions  — per-agent execution logs for observability
repository_indexes — atomically published, immutable RAG snapshot metadata
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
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
from src.execution.control import ExecutionRecord, ExecutionState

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


class ExecutionRunRow(Base):
    """One durable queue/control record per task execution."""

    __tablename__ = "execution_runs"

    task_id = Column(PG_UUID(as_uuid=True), primary_key=True)
    state = Column(String(32), nullable=False, index=True)
    attempt = Column(Integer, nullable=False, default=0)
    resume_requested = Column(Boolean, nullable=False, default=False)
    current_stage = Column(String(64), nullable=True)
    progress_percent = Column(Float, nullable=False, default=0.0)
    worker_id = Column(String(128), nullable=True)
    queue_job_id = Column(String(128), nullable=True)
    started_at = Column(DateTime(timezone=True), nullable=True)
    heartbeat_at = Column(DateTime(timezone=True), nullable=True, index=True)
    finished_at = Column(DateTime(timezone=True), nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False)
    last_error = Column(Text, nullable=True)


class RepositoryIndexRow(Base):
    """Atomic publication record for one immutable repository index generation."""

    __tablename__ = "repository_indexes"

    generation = Column(String(64), primary_key=True)
    repository_id = Column(String(64), nullable=False, index=True)
    revision = Column(String(40), nullable=False, index=True)
    index_signature = Column(String(128), nullable=False, index=True)
    status = Column(String(16), nullable=False)
    point_count = Column(Integer, nullable=False)
    manifest = Column(JSONB, nullable=False)
    stats = Column(JSONB, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False)
    ready_at = Column(DateTime(timezone=True), nullable=True)


# ── Database manager ──────────────────────────────────────────────────────────

class Database:
    """Async PostgreSQL database manager."""

    supports_distributed_index_lock = True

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

    @asynccontextmanager
    async def repository_index_lock(self, identity: str):
        """Serialize one index identity across API/worker processes with PostgreSQL."""
        connection = await self.engine.connect()
        try:
            await connection.execute(
                text("SELECT pg_advisory_lock(hashtextextended(:identity, 0))"),
                {"identity": identity},
            )
            yield
        finally:
            try:
                await connection.execute(
                    text("SELECT pg_advisory_unlock(hashtextextended(:identity, 0))"),
                    {"identity": identity},
                )
            finally:
                await connection.close()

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

    async def claim_pending_task(self, task_id: UUID) -> bool:
        """Atomically transition one pending task to executing.

        The compare-and-set prevents duplicate API requests or workers from
        starting two orchestrators against the same worktree.
        """
        from sqlalchemy import update

        async with self.session_factory() as session:
            async with session.begin():
                result = await session.execute(
                    update(TaskRow)
                    .where(TaskRow.id == task_id, TaskRow.status == TaskStatus.PENDING.value)
                    .values(status=TaskStatus.EXECUTING.value, updated_at=datetime.now(timezone.utc))
                )
                return result.rowcount == 1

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

    # ── Durable execution queue/control ─────────────────────────────────────

    async def enqueue_execution(self, task_id: UUID, *, resume: bool = False) -> ExecutionRecord:
        now = datetime.now(timezone.utc)
        async with self.session_factory() as session:
            async with session.begin():
                row = await session.get(ExecutionRunRow, task_id)
                if row is None:
                    row = ExecutionRunRow(task_id=task_id, attempt=0)
                    session.add(row)
                row.state = ExecutionState.QUEUED.value
                row.resume_requested = resume
                row.worker_id = None
                row.queue_job_id = None
                row.finished_at = None
                row.last_error = None
                row.updated_at = now
                if not resume:
                    row.current_stage = None
                    row.progress_percent = 0.0
                    row.started_at = None
                    row.heartbeat_at = None
            await session.refresh(row)
            return self._execution_record(row)

    async def claim_execution(self, task_id: UUID, worker_id: str) -> bool:
        from sqlalchemy import update

        now = datetime.now(timezone.utc)
        async with self.session_factory() as session:
            async with session.begin():
                result = await session.execute(
                    update(ExecutionRunRow)
                    .where(
                        ExecutionRunRow.task_id == task_id,
                        ExecutionRunRow.state == ExecutionState.QUEUED.value,
                    )
                    .values(
                        state=ExecutionState.RUNNING.value,
                        attempt=ExecutionRunRow.attempt + 1,
                        worker_id=worker_id,
                        started_at=now,
                        heartbeat_at=now,
                        updated_at=now,
                    )
                )
                return result.rowcount == 1

    async def set_execution_job(self, task_id: UUID, queue_job_id: str) -> None:
        from sqlalchemy import update

        async with self.session_factory() as session:
            async with session.begin():
                await session.execute(
                    update(ExecutionRunRow)
                    .where(ExecutionRunRow.task_id == task_id)
                    .values(queue_job_id=queue_job_id, updated_at=datetime.now(timezone.utc))
                )

    async def heartbeat_execution(
        self, task_id: UUID, stage: str, progress_percent: float
    ) -> None:
        from sqlalchemy import update

        now = datetime.now(timezone.utc)
        async with self.session_factory() as session:
            async with session.begin():
                await session.execute(
                    update(ExecutionRunRow)
                    .where(
                        ExecutionRunRow.task_id == task_id,
                        ExecutionRunRow.state.in_([
                            ExecutionState.RUNNING.value,
                            ExecutionState.CANCELLATION_REQUESTED.value,
                        ]),
                    )
                    .values(
                        current_stage=stage,
                        progress_percent=max(0.0, min(100.0, progress_percent)),
                        heartbeat_at=now,
                        updated_at=now,
                    )
                )

    async def request_cancellation(self, task_id: UUID) -> bool:
        from sqlalchemy import update

        async with self.session_factory() as session:
            async with session.begin():
                result = await session.execute(
                    update(ExecutionRunRow)
                    .where(
                        ExecutionRunRow.task_id == task_id,
                        ExecutionRunRow.state.in_([
                            ExecutionState.QUEUED.value,
                            ExecutionState.RUNNING.value,
                        ]),
                    )
                    .values(
                        state=ExecutionState.CANCELLATION_REQUESTED.value,
                        updated_at=datetime.now(timezone.utc),
                    )
                )
                return result.rowcount == 1

    async def cancellation_requested(self, task_id: UUID) -> bool:
        record = await self.get_execution(task_id)
        return bool(record and record.state == ExecutionState.CANCELLATION_REQUESTED)

    async def finish_execution(
        self, task_id: UUID, state: ExecutionState, *, error: str | None = None
    ) -> None:
        if state not in {
            ExecutionState.CANCELLED, ExecutionState.SUCCEEDED, ExecutionState.FAILED,
        }:
            raise ValueError("Execution can only finish in a terminal state")
        from sqlalchemy import update

        now = datetime.now(timezone.utc)
        async with self.session_factory() as session:
            async with session.begin():
                await session.execute(
                    update(ExecutionRunRow)
                    .where(ExecutionRunRow.task_id == task_id)
                    .values(
                        state=state.value,
                        progress_percent=100.0 if state == ExecutionState.SUCCEEDED else ExecutionRunRow.progress_percent,
                        heartbeat_at=now,
                        finished_at=now,
                        updated_at=now,
                        last_error=error,
                    )
                )

    async def get_execution(self, task_id: UUID) -> ExecutionRecord | None:
        async with self.session_factory() as session:
            row = await session.get(ExecutionRunRow, task_id)
            return self._execution_record(row) if row else None

    async def recover_stale_executions(
        self, stale_after_seconds: int
    ) -> list[ExecutionRecord]:
        """Return pending jobs and atomically requeue abandoned worker leases."""
        from sqlalchemy import or_, select

        cutoff = datetime.now(timezone.utc) - timedelta(seconds=stale_after_seconds)
        recovered: list[ExecutionRecord] = []
        async with self.session_factory() as session:
            async with session.begin():
                result = await session.execute(
                    select(ExecutionRunRow).where(
                        or_(
                            ExecutionRunRow.state == ExecutionState.QUEUED.value,
                            (
                                (ExecutionRunRow.state == ExecutionState.RUNNING.value)
                                & (ExecutionRunRow.heartbeat_at < cutoff)
                            ),
                        )
                    ).with_for_update(skip_locked=True)
                )
                for row in result.scalars():
                    if row.state == ExecutionState.RUNNING.value:
                        row.state = ExecutionState.QUEUED.value
                        row.resume_requested = True
                        row.worker_id = None
                        row.queue_job_id = None
                        row.updated_at = datetime.now(timezone.utc)
                        row.last_error = "Recovered after stale worker heartbeat"
                    recovered.append(self._execution_record(row))
        return recovered

    @staticmethod
    def _execution_record(row: ExecutionRunRow) -> ExecutionRecord:
        return ExecutionRecord(
            task_id=row.task_id,
            state=ExecutionState(row.state),
            attempt=row.attempt,
            resume_requested=row.resume_requested,
            current_stage=row.current_stage,
            progress_percent=row.progress_percent,
            worker_id=row.worker_id,
            queue_job_id=row.queue_job_id,
            started_at=row.started_at,
            heartbeat_at=row.heartbeat_at,
            finished_at=row.finished_at,
            updated_at=row.updated_at,
            last_error=row.last_error,
        )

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

    # ── Repository index publication ─────────────────────────────────────────

    async def get_ready_repository_index(
        self, repository_id: str, revision: str, index_signature: str
    ) -> dict[str, Any] | None:
        """Return the exact READY generation for a versioned snapshot."""
        from sqlalchemy import select

        async with self.session_factory() as session:
            result = await session.execute(
                select(RepositoryIndexRow).where(
                    RepositoryIndexRow.repository_id == repository_id,
                    RepositoryIndexRow.revision == revision,
                    RepositoryIndexRow.index_signature == index_signature,
                    RepositoryIndexRow.status == "ready",
                )
            )
            row = result.scalar_one_or_none()
            if row is None:
                return None
            return {
                "generation": row.generation,
                "repository_id": row.repository_id,
                "revision": row.revision,
                "index_signature": row.index_signature,
                "point_count": row.point_count,
                "manifest": row.manifest,
                "stats": row.stats or {},
            }

    async def publish_repository_index(
        self,
        *,
        generation: str,
        repository_id: str,
        revision: str,
        index_signature: str,
        point_count: int,
        manifest: dict[str, Any],
        stats: dict[str, Any],
    ) -> None:
        """Atomically publish a fully verified generation as READY."""
        now = datetime.now(timezone.utc)
        async with self.session_factory() as session:
            async with session.begin():
                row = await session.get(RepositoryIndexRow, generation)
                if row is None:
                    row = RepositoryIndexRow(generation=generation, created_at=now)
                    session.add(row)
                row.repository_id = repository_id
                row.revision = revision
                row.index_signature = index_signature
                row.status = "ready"
                row.point_count = point_count
                row.manifest = manifest
                row.stats = stats
                row.ready_at = now
