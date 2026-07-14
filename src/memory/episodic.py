"""Append-only task events retained as the raw episodic audit log.

Semantic episodic recall is implemented by :mod:`src.memory.service`, where
repository and revision scoping is mandatory.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from src.core.models import AgentType, Task, TaskEvent

if TYPE_CHECKING:
    from src.core.database import Database


class EpisodicEventLog:
    def __init__(self, db: "Database") -> None:
        self.db = db

    async def record_event(
        self,
        task_id: UUID,
        event_type: str,
        agent_type: AgentType | None,
        data: dict,
    ) -> TaskEvent:
        return await self.db.append_event(task_id, event_type, agent_type, data)

    async def get_history(self, task_id: UUID) -> list[TaskEvent]:
        return await self.db.get_task_events(task_id)

    async def get_recent_tasks(self, limit: int = 10) -> list[Task]:
        return await self.db.list_tasks(skip=0, limit=limit)
