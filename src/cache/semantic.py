"""Semantic task result cache backed by Qdrant.

Before running the full 5-agent pipeline, the API checks whether a
semantically-similar task has already been solved. If the cosine similarity
between the incoming task description and a cached task exceeds
SEMANTIC_CACHE_THRESHOLD, the cached result is returned immediately —
skipping all agent execution and LLM costs.

Cache entries are stored in a dedicated Qdrant collection ("task_cache")
separate from the RAG codebase collection so the two never interfere.

Embedding model: nomic-embed-text (768 dimensions) — same as the RAG retriever
so no extra model loading is required.
"""

from __future__ import annotations

import json
from typing import Any, TYPE_CHECKING
from uuid import uuid4

import structlog
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct

if TYPE_CHECKING:
    from src.core.config import Settings
    from src.core.llm import LLMProvider

logger = structlog.get_logger(__name__)

_EMBEDDING_DIM = 768       # nomic-embed-text output dimension
_COLLECTION = "task_cache"


class SemanticTaskCache:
    """Qdrant-backed semantic cache for completed task results.

    Writes happen after every successful orchestrator run.
    Reads happen before dispatching a new task — cache hit short-circuits
    the entire pipeline.
    """

    def __init__(self, settings: "Settings", llm: "LLMProvider") -> None:
        self.settings = settings
        self.llm = llm
        self.threshold: float = settings.semantic_cache_threshold
        self._client = QdrantClient(url=settings.qdrant_url)
        self._ensure_collection()

    # ── Public API ────────────────────────────────────────────────────────────

    async def get(self, description: str) -> dict[str, Any] | None:
        """Return cached result if a similar task was solved before, else None."""
        if not self.settings.semantic_cache_enabled:
            return None

        try:
            embedding = await self.llm.embed([description[:500]])
            if not embedding or not embedding[0]:
                return None

            results = self._client.query_points(
                collection_name=_COLLECTION,
                query=embedding[0],
                limit=1,
                with_payload=True,
            )

            if not results.points:
                return None

            best = results.points[0]
            if best.score >= self.threshold:
                cached_desc = (best.payload or {}).get("description", "")[:80]
                logger.info(
                    "semantic_cache_hit",
                    score=round(best.score, 4),
                    cached_task=cached_desc,
                )
                return (best.payload or {}).get("result")

            logger.debug("semantic_cache_miss", best_score=round(best.score, 4))
            return None

        except Exception as exc:
            logger.warning("semantic_cache_get_error", error=str(exc))
            return None

    async def set(self, description: str, result: dict[str, Any]) -> None:
        """Store a task result in the cache."""
        if not self.settings.semantic_cache_enabled:
            return

        try:
            embedding = await self.llm.embed([description[:500]])
            if not embedding or not embedding[0]:
                return

            self._client.upsert(
                collection_name=_COLLECTION,
                points=[
                    PointStruct(
                        id=str(uuid4()),
                        vector=embedding[0],
                        payload={"description": description, "result": result},
                    )
                ],
            )
            logger.info("semantic_cache_stored", description=description[:80])

        except Exception as exc:
            logger.warning("semantic_cache_set_error", error=str(exc))

    # ── Internal ──────────────────────────────────────────────────────────────

    def _ensure_collection(self) -> None:
        """Create the Qdrant collection if it does not exist yet."""
        try:
            existing = {c.name for c in self._client.get_collections().collections}
            if _COLLECTION not in existing:
                self._client.create_collection(
                    collection_name=_COLLECTION,
                    vectors_config=VectorParams(size=_EMBEDDING_DIM, distance=Distance.COSINE),
                )
                logger.info("semantic_cache_collection_created", collection=_COLLECTION)
        except Exception as exc:
            logger.warning("semantic_cache_collection_error", error=str(exc))
