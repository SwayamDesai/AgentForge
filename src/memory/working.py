"""Working memory — Redis-backed per-task scratchpad with TTL.

Keys are namespaced as  memory:{task_id}:{key}
TTL defaults to 2 hours; cleared explicitly on task completion.
"""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID

import structlog

logger = structlog.get_logger(__name__)

_DEFAULT_TTL = 7200  # 2 hours


class WorkingMemory:
    """Short-term, per-task memory stored in Redis."""

    def __init__(self, redis_url: str) -> None:
        self._redis_url = redis_url
        self._client: Any = None

    async def _get_client(self) -> Any:
        if self._client is None:
            import redis.asyncio as aioredis
            self._client = await aioredis.from_url(self._redis_url, decode_responses=True)
        return self._client

    @staticmethod
    def _key(task_id: UUID, key: str) -> str:
        return f"memory:{task_id}:{key}"

    async def set(self, task_id: UUID, key: str, value: Any, ttl: int = _DEFAULT_TTL) -> None:
        """Store *value* under *key* for *task_id* with TTL seconds expiry."""
        client = await self._get_client()
        redis_key = self._key(task_id, key)
        serialized = json.dumps(value)
        await client.setex(redis_key, ttl, serialized)
        logger.debug("memory_set", task_id=str(task_id), key=key)

    async def get(self, task_id: UUID, key: str) -> Any:
        """Retrieve a value; returns None if missing or expired."""
        client = await self._get_client()
        raw = await client.get(self._key(task_id, key))
        if raw is None:
            return None
        return json.loads(raw)

    async def get_all(self, task_id: UUID) -> dict[str, Any]:
        """Return all stored key-value pairs for a task."""
        client = await self._get_client()
        pattern = f"memory:{task_id}:*"
        keys = await client.keys(pattern)
        if not keys:
            return {}
        values = await client.mget(*keys)
        result: dict[str, Any] = {}
        prefix = f"memory:{task_id}:"
        for k, v in zip(keys, values):
            short_key = k[len(prefix):]
            result[short_key] = json.loads(v) if v is not None else None
        return result

    async def clear(self, task_id: UUID) -> None:
        """Delete all working memory for a task."""
        client = await self._get_client()
        pattern = f"memory:{task_id}:*"
        keys = await client.keys(pattern)
        if keys:
            await client.delete(*keys)
        logger.debug("memory_cleared", task_id=str(task_id))
