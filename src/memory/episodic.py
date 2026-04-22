"""Episodic memory — two layers.

1. EpisodicMemory (event sourcing)
   Thin wrapper around PostgreSQL task_events table.
   Every agent action is recorded as an immutable event.
   Task state can be fully reconstructed by replaying events.

2. SemanticEpisodicMemory (vector-backed)
   Stores past task *outcomes* in Qdrant so agents can retrieve
   "what happened last time I tried something similar" and learn
   from past successes and failures.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any
from uuid import UUID

import structlog

from src.core.models import AgentType, Task, TaskEvent

if TYPE_CHECKING:
    from src.core.database import Database
    from src.core.llm import LLMProvider

logger = structlog.get_logger(__name__)

_COLLECTION = "episodic_memory"
_VECTOR_SIZE = 768  # nomic-embed-text output dimension
_TOP_K = 3          # episodes to retrieve per task
_MIN_SCORE = 0.75   # lower than semantic cache — we want broad matches


# ── Layer 1: Event Sourcing ───────────────────────────────────────────────────

class EpisodicMemory:
    """Records and replays task events for learning from history."""

    def __init__(self, db: "Database") -> None:
        self.db = db

    async def record_event(
        self,
        task_id: UUID,
        event_type: str,
        agent_type: AgentType | None,
        data: dict,
    ) -> TaskEvent:
        """Append an immutable event to the event store."""
        event = await self.db.append_event(task_id, event_type, agent_type, data)
        logger.debug(
            "episodic_event_recorded",
            task_id=str(task_id),
            event_type=event_type,
            agent=agent_type.value if agent_type else None,
        )
        return event

    async def get_history(self, task_id: UUID) -> list[TaskEvent]:
        """Replay all events for a task in chronological order."""
        return await self.db.get_task_events(task_id)

    async def get_recent_tasks(self, limit: int = 10) -> list[Task]:
        """Return the most recently created tasks (for contextual learning)."""
        return await self.db.list_tasks(skip=0, limit=limit)


# ── Layer 2: Semantic Episodic Memory ─────────────────────────────────────────

class SemanticEpisodicMemory:
    """Vector-backed episodic memory using Qdrant.

    Stores past task outcomes and retrieves semantically similar
    experiences to help agents learn from history.

    Each stored episode contains:
      - task_description: what was asked
      - status: completed | failed
      - files_created: list of files written
      - key_learnings: what the agent learned / what to watch out for
      - errors: any errors encountered
      - summary: agent's final summary
      - timestamp: unix timestamp
      - cost_usd: total LLM cost
    """

    def __init__(self, qdrant_url: str, llm: "LLMProvider") -> None:
        from qdrant_client import QdrantClient
        from qdrant_client.http.models import Distance, VectorParams

        self._client = QdrantClient(url=qdrant_url)
        self._llm = llm
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        from qdrant_client.http.models import Distance, VectorParams
        from qdrant_client.http.exceptions import UnexpectedResponse

        try:
            self._client.get_collection(_COLLECTION)
        except Exception:
            self._client.create_collection(
                collection_name=_COLLECTION,
                vectors_config=VectorParams(size=_VECTOR_SIZE, distance=Distance.COSINE),
            )
            logger.info("episodic_collection_created", collection=_COLLECTION)

    # ── Write ─────────────────────────────────────────────────────────────────

    async def store(
        self,
        task: Task,
        result: dict[str, Any],
        duration_seconds: float = 0.0,
    ) -> None:
        """Store a completed task outcome as an episodic memory."""
        from qdrant_client.http.models import PointStruct
        import uuid as _uuid

        agent_results = result.get("agent_results", {})
        coding = agent_results.get("coding", {})
        files_created = [f.get("path", "") for f in coding.get("files_created", [])]
        errors = [
            v.get("error", "")
            for v in agent_results.values()
            if isinstance(v, dict) and v.get("error")
        ]
        summary = coding.get("summary", "") or result.get("final_output", {}) or ""
        if isinstance(summary, dict):
            summary = str(summary)

        key_learnings = _extract_learnings(coding, errors)

        payload: dict[str, Any] = {
            "task_id": str(task.task_id),
            "task_description": task.description[:500],
            "task_title": task.title,
            "status": result.get("status", "unknown"),
            "files_created": files_created,
            "errors": [e for e in errors if e],
            "key_learnings": key_learnings,
            "summary": str(summary)[:300],
            "timestamp": time.time(),
            "duration_seconds": round(duration_seconds, 1),
            "cost_usd": round(coding.get("total_cost_usd", 0.0), 6),
        }

        try:
            embeddings = await self._llm.embed([task.description])
            vector = embeddings[0]

            self._client.upsert(
                collection_name=_COLLECTION,
                points=[PointStruct(
                    id=str(_uuid.uuid4()),
                    vector=vector,
                    payload=payload,
                )],
            )
            logger.info(
                "episodic_stored",
                task_id=str(task.task_id),
                status=payload["status"],
                files=len(files_created),
                learnings=len(key_learnings),
            )
        except Exception as exc:
            logger.warning("episodic_store_failed", error=str(exc))

    # ── Read ──────────────────────────────────────────────────────────────────

    async def retrieve(self, task_description: str) -> list[dict[str, Any]]:
        """Retrieve the top-K most similar past episodes.

        Returns a list of episode payloads sorted by similarity (descending).
        Returns an empty list if Qdrant is unavailable or no matches found.
        """
        try:
            embeddings = await self._llm.embed([task_description])
            vector = embeddings[0]

            results = self._client.query_points(
                collection_name=_COLLECTION,
                query=vector,
                limit=_TOP_K,
                score_threshold=_MIN_SCORE,
                with_payload=True,
            )
            episodes = []
            for hit in results.points:
                ep = dict(hit.payload)
                ep["_similarity"] = round(hit.score, 3)
                episodes.append(ep)

            logger.info(
                "episodic_retrieved",
                query_len=len(task_description),
                hits=len(episodes),
            )
            return episodes

        except Exception as exc:
            logger.warning("episodic_retrieve_failed", error=str(exc))
            return []

    def format_context(self, episodes: list[dict[str, Any]]) -> str:
        """Format retrieved episodes as a context block for agent injection."""
        if not episodes:
            return ""

        lines = ["## Past Experience (Episodic Memory)\n"]
        lines.append(
            "The following similar tasks were completed before. "
            "Use these learnings to avoid past mistakes:\n"
        )

        for i, ep in enumerate(episodes, 1):
            status_icon = "✓" if ep.get("status") == "completed" else "✗"
            lines.append(f"### Episode {i} [{status_icon} {ep.get('status', 'unknown')}]")
            lines.append(f"**Task:** {ep.get('task_title', ep.get('task_description', ''))[:120]}")

            if ep.get("files_created"):
                lines.append(f"**Files written:** {', '.join(ep['files_created'])}")

            if ep.get("key_learnings"):
                lines.append("**Key learnings:**")
                for learning in ep["key_learnings"][:3]:
                    lines.append(f"  - {learning}")

            if ep.get("errors"):
                lines.append("**Errors encountered:**")
                for err in ep["errors"][:2]:
                    lines.append(f"  - {err[:120]}")

            lines.append("")

        return "\n".join(lines)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _extract_learnings(coding_result: dict[str, Any], errors: list[str]) -> list[str]:
    """Extract actionable learnings from a task result."""
    learnings: list[str] = []

    files = [f.get("path", "") for f in coding_result.get("files_created", [])]
    if files:
        learnings.append(f"Successfully created: {', '.join(files)}")

    if errors:
        for err in errors[:2]:
            if err:
                learnings.append(f"Watch out for: {err[:100]}")

    summary = coding_result.get("summary", "") or ""
    if summary and len(summary) > 20:
        first_sentence = summary.split(".")[0]
        if first_sentence:
            learnings.append(first_sentence[:120])

    return learnings
