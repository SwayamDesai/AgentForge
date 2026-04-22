"""Semantic memory — Qdrant-backed long-term learnings distilled from past tasks.

Agents can store a brief summary of what they learned (task_summary + outcome)
and recall similar learnings by semantic similarity.
"""

from __future__ import annotations

import hashlib
from typing import Any, TYPE_CHECKING

import structlog

if TYPE_CHECKING:
    from src.core.llm import LLMProvider
    from src.core.config import Settings

logger = structlog.get_logger(__name__)

_COLLECTION = "agent_memory"
_EMBED_DIM = 768


class SemanticMemory:
    """Long-term, cross-task memory using Qdrant for similarity search."""

    def __init__(self, settings: "Settings", llm_provider: "LLMProvider") -> None:
        self.settings = settings
        self.llm = llm_provider
        from qdrant_client import QdrantClient
        from qdrant_client.http.models import Distance, VectorParams
        self.client = QdrantClient(url=settings.qdrant_url)
        collections = [c.name for c in self.client.get_collections().collections]
        if _COLLECTION not in collections:
            self.client.create_collection(
                collection_name=_COLLECTION,
                vectors_config=VectorParams(size=_EMBED_DIM, distance=Distance.COSINE),
            )
            logger.info("semantic_memory_collection_created")

    async def store_learning(
        self,
        task_summary: str,
        outcome: str,
        tags: list[str] | None = None,
    ) -> None:
        """Embed and persist a distilled learning from a completed task."""
        text = f"Task: {task_summary}\nOutcome: {outcome}"
        embedding = await self.llm.embed([text])
        if not embedding or not embedding[0]:
            return

        from qdrant_client.http.models import PointStruct
        point_id = _stable_id(text)
        payload: dict[str, Any] = {
            "task_summary": task_summary,
            "outcome": outcome,
            "tags": tags or [],
            "text": text,
        }
        self.client.upsert(
            collection_name=_COLLECTION,
            points=[PointStruct(id=point_id, vector=embedding[0], payload=payload)],
        )
        logger.info("semantic_memory_stored", summary=task_summary[:80])

    async def recall(self, query: str, n: int = 3) -> list[str]:
        """Retrieve *n* past learnings most relevant to *query*."""
        try:
            embedding = await self.llm.embed([query])
            if not embedding or not embedding[0]:
                return []
            response = self.client.query_points(
                collection_name=_COLLECTION,
                query=embedding[0],
                limit=n,
                with_payload=True,
            )
            return [hit.payload.get("text", "") for hit in response.points if hit.payload]
        except Exception as exc:
            logger.warning("semantic_recall_error", error=str(exc))
            return []


def _stable_id(text: str) -> int:
    digest = hashlib.md5(text.encode()).hexdigest()
    return int(digest[:16], 16) & 0x7FFFFFFFFFFFFFFF
