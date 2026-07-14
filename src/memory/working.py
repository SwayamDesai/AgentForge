"""Bounded, task-scoped working memory backed by Redis."""

from __future__ import annotations

from typing import Any

import structlog

from src.memory.models import MemoryScope, WorkingState

logger = structlog.get_logger(__name__)


class WorkingMemory:
    """Store one typed lifecycle snapshot per task with an explicit TTL."""

    def __init__(self, redis_url: str, ttl_seconds: int = 7_200) -> None:
        self._redis_url = redis_url
        self._ttl = ttl_seconds
        self._client: Any = None

    async def _get_client(self) -> Any:
        if self._client is None:
            import redis.asyncio as aioredis

            self._client = await aioredis.from_url(
                self._redis_url, decode_responses=True
            )
        return self._client

    @staticmethod
    def _key(scope: MemoryScope) -> str:
        if scope.task_id is None:
            raise ValueError("Working memory requires a task-scoped identity")
        return f"agent-memory:working:{scope.namespace}:{scope.task_id}"

    async def save(self, state: WorkingState) -> None:
        client = await self._get_client()
        await client.set(
            self._key(state.scope),
            state.model_dump_json(),
            ex=self._ttl,
        )
        logger.debug(
            "working_memory_saved",
            task_id=str(state.scope.task_id),
            stage=state.stage,
        )

    async def load(self, scope: MemoryScope) -> WorkingState | None:
        client = await self._get_client()
        raw = await client.get(self._key(scope))
        return WorkingState.model_validate_json(raw) if raw else None

    async def clear(self, scope: MemoryScope) -> None:
        client = await self._get_client()
        await client.delete(self._key(scope))
        logger.debug("working_memory_cleared", task_id=str(scope.task_id))

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class InMemoryWorkingMemory:
    """Small deterministic working store for tests and embedded operation."""

    def __init__(self) -> None:
        self.states: dict[str, WorkingState] = {}

    async def save(self, state: WorkingState) -> None:
        self.states[WorkingMemory._key(state.scope)] = state.model_copy(deep=True)

    async def load(self, scope: MemoryScope) -> WorkingState | None:
        state = self.states.get(WorkingMemory._key(scope))
        return state.model_copy(deep=True) if state else None

    async def clear(self, scope: MemoryScope) -> None:
        self.states.pop(WorkingMemory._key(scope), None)

    async def close(self) -> None:
        return None
