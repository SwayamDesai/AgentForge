"""Lifecycle-managed durable LangGraph checkpointer."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from langgraph.checkpoint.memory import MemorySaver


def checkpoint_dsn(sqlalchemy_url: str) -> str:
    """Convert the application's SQLAlchemy URL to psycopg's connection URL."""
    return sqlalchemy_url.replace("postgresql+asyncpg://", "postgresql://", 1)


@asynccontextmanager
async def open_checkpointer(settings: Any) -> AsyncIterator[Any]:
    if not settings.execution_durable_checkpoints:
        yield MemorySaver()
        return

    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    async with AsyncPostgresSaver.from_conn_string(
        checkpoint_dsn(settings.postgres_url)
    ) as checkpointer:
        await checkpointer.setup()
        yield checkpointer
