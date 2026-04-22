"""RAG retriever — fetches relevant code context from Qdrant.

Patterns implemented
--------------------
Cache-aside  — Redis caches query results for 1 hour; key = SHA-256(query+filters)
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, TYPE_CHECKING

import structlog
from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue

from src.core.config import Settings
from src.core.models import RAGContext

if TYPE_CHECKING:
    from src.core.llm import LLMProvider

logger = structlog.get_logger(__name__)

_CACHE_TTL_SECONDS = 3600  # 1 hour


class RAGRetriever:
    """Retrieve relevant code context from Qdrant with Redis cache-aside."""

    def __init__(self, settings: Settings, llm_provider: "LLMProvider") -> None:
        self.settings = settings
        self.llm = llm_provider
        self.client = QdrantClient(url=settings.qdrant_url)
        self._redis: Any = None  # set lazily via _get_redis()

    async def _get_redis(self) -> Any:
        """Lazily create a Redis client (non-fatal if Redis is unavailable)."""
        if self._redis is not None:
            return self._redis
        try:
            import redis.asyncio as aioredis
            self._redis = await aioredis.from_url(self.settings.redis_url, decode_responses=True)
            return self._redis
        except Exception as exc:
            logger.warning("redis_unavailable", error=str(exc))
            return None

    # ── Public API ────────────────────────────────────────────────────────────

    async def retrieve(
        self,
        query: str,
        n_results: int = 5,
        filter_language: str | None = None,
    ) -> RAGContext:
        """Return the top-N most relevant code chunks for *query*.

        Cache-aside: check Redis first; populate on miss.
        """
        cache_key = _cache_key(query, n_results, filter_language)

        # Cache read
        redis = await self._get_redis()
        if redis:
            try:
                cached = await redis.get(cache_key)
                if cached:
                    data = json.loads(cached)
                    logger.debug("rag_cache_hit", query=query[:60])
                    return RAGContext(**data)
            except Exception:
                pass

        logger.info("rag_retrieve", query=query[:120], n_results=n_results, language=filter_language)

        # Embed the query — nomic-embed-text has a 2048-token limit;
        # truncate to 500 chars to stay safely within it.
        try:
            query_embedding = await self.llm.embed([query[:500]])
        except Exception as exc:
            logger.error("embed_error", error=str(exc))
            return RAGContext(chunks=[], sources=[], scores=[])

        if not query_embedding or not query_embedding[0]:
            return RAGContext(chunks=[], sources=[], scores=[])

        # Build optional language filter
        search_filter: Filter | None = None
        if filter_language:
            search_filter = Filter(must=[
                FieldCondition(key="language", match=MatchValue(value=filter_language))
            ])

        # Query Qdrant
        try:
            collection_name = self.settings.qdrant_collection
            response = self.client.query_points(
                collection_name=collection_name,
                query=query_embedding[0],
                limit=n_results,
                query_filter=search_filter,
                with_payload=True,
            )
            results = response.points
        except Exception as exc:
            logger.error("qdrant_search_error", error=str(exc))
            return RAGContext(chunks=[], sources=[], scores=[])

        chunks: list[str] = []
        sources: list[str] = []
        scores: list[float] = []
        for hit in results:
            payload = hit.payload or {}
            chunks.append(payload.get("text", ""))
            sources.append(payload.get("file_path", "unknown"))
            scores.append(float(hit.score))

        ctx = RAGContext(chunks=chunks, sources=sources, scores=scores)

        # Cache write
        if redis:
            try:
                await redis.setex(cache_key, _CACHE_TTL_SECONDS, json.dumps(ctx.model_dump()))
            except Exception:
                pass

        logger.info(
            "rag_results",
            num_results=len(chunks),
            top_score=round(scores[0], 4) if scores else 0.0,
        )
        return ctx

    async def retrieve_for_task(
        self,
        task_description: str,
        language: str | None = None,
    ) -> RAGContext:
        """Higher-level retrieval with query reformulation."""
        query = f"code implementation for: {task_description.strip()}"
        return await self.retrieve(query=query, n_results=8, filter_language=language)


def _cache_key(query: str, n_results: int, language: str | None) -> str:
    raw = f"{query}|{n_results}|{language or ''}".encode()
    return "rag:" + hashlib.sha256(raw).hexdigest()
