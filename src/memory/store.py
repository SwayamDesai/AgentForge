"""Durable memory storage with exact Qdrant scope filtering."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Protocol

import structlog

from src.core.config import Settings
from src.core.llm import LLMProvider
from src.memory.models import DurableMemoryRecord, MemoryHit, MemoryLayer, MemoryScope

logger = structlog.get_logger(__name__)


class DurableMemoryStore(Protocol):
    async def upsert(self, records: list[DurableMemoryRecord]) -> None: ...

    async def list_records(
        self,
        scope: MemoryScope,
        layer: MemoryLayer,
        *,
        metadata_key: str,
        metadata_value: str,
        now: datetime,
        limit: int = 100,
    ) -> list[DurableMemoryRecord]: ...

    async def search(
        self,
        query: str,
        scope: MemoryScope,
        layers: list[MemoryLayer],
        *,
        limit: int,
        min_similarity: float,
        now: datetime,
    ) -> list[MemoryHit]: ...


class QdrantMemoryStore:
    """Qdrant-backed durable source for verified agent memories.

    This project intentionally uses one durable source instead of claiming an
    atomic PostgreSQL/Qdrant dual write.  Every query carries mandatory exact
    repository and revision filters; there is no global fallback.
    """

    def __init__(self, settings: Settings, llm: LLMProvider) -> None:
        from qdrant_client import AsyncQdrantClient

        self.settings = settings
        self.llm = llm
        self.collection = settings.memory_collection
        self.client = AsyncQdrantClient(url=settings.qdrant_url)
        self._ready = False

    async def _ensure_collection(self) -> None:
        if self._ready:
            return
        from qdrant_client.http.models import Distance, VectorParams

        try:
            info = await self.client.get_collection(self.collection)
            configured = getattr(getattr(info.config.params, "vectors", None), "size", None)
            if configured is not None and configured != self.settings.embedding_dimension:
                raise RuntimeError(
                    f"Memory collection dimension {configured} does not match "
                    f"configured dimension {self.settings.embedding_dimension}"
                )
        except Exception as exc:
            if "does not match" in str(exc):
                raise
            await self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(
                    size=self.settings.embedding_dimension,
                    distance=Distance.COSINE,
                ),
            )
        self._ready = True

    async def upsert(self, records: list[DurableMemoryRecord]) -> None:
        if not records:
            return
        await self._ensure_collection()
        vectors = await self.llm.embed([record.content for record in records])
        if len(vectors) != len(records):
            raise RuntimeError("Embedding provider returned an incomplete memory batch")
        from qdrant_client.http.models import PointStruct

        points = []
        for record, vector in zip(records, vectors):
            if len(vector) != self.settings.embedding_dimension:
                raise RuntimeError("Memory embedding dimension mismatch")
            payload = record.model_dump(mode="json")
            payload.update(
                {
                    "repository_id": record.scope.repository_id,
                    "revision": record.scope.revision,
                    "layer": record.layer.value,
                    "expires_at_epoch": record.expires_at.timestamp(),
                }
            )
            points.append(
                PointStruct(id=str(record.memory_id), vector=vector, payload=payload)
            )
        await self.client.upsert(
            collection_name=self.collection,
            points=points,
            wait=True,
        )

    async def search(
        self,
        query: str,
        scope: MemoryScope,
        layers: list[MemoryLayer],
        *,
        limit: int,
        min_similarity: float,
        now: datetime,
    ) -> list[MemoryHit]:
        if not layers:
            return []
        await self._ensure_collection()
        vectors = await self.llm.embed([query])
        if not vectors or len(vectors[0]) != self.settings.embedding_dimension:
            return []
        from qdrant_client.http.models import (
            FieldCondition,
            Filter,
            MatchAny,
            MatchValue,
            Range,
        )

        query_filter = Filter(
            must=[
                FieldCondition(
                    key="repository_id", match=MatchValue(value=scope.repository_id)
                ),
                FieldCondition(key="revision", match=MatchValue(value=scope.revision)),
                FieldCondition(
                    key="layer",
                    match=MatchAny(any=[layer.value for layer in layers]),
                ),
                FieldCondition(key="verified", match=MatchValue(value=True)),
                FieldCondition(
                    key="expires_at_epoch", range=Range(gt=now.timestamp())
                ),
            ]
        )
        response = await self.client.query_points(
            collection_name=self.collection,
            query=vectors[0],
            query_filter=query_filter,
            limit=limit,
            score_threshold=min_similarity,
            with_payload=True,
        )
        hits: list[MemoryHit] = []
        for point in response.points:
            record = DurableMemoryRecord.model_validate(point.payload)
            if not _scope_matches(record.scope, scope) or record.expires_at <= now:
                logger.error("memory_scope_invariant_violation", memory_id=str(record.memory_id))
                continue
            similarity = max(0.0, min(1.0, float(point.score)))
            hits.append(
                MemoryHit(
                    record=record,
                    similarity=similarity,
                    score=_rank_score(record, similarity, now),
                )
            )
        return sorted(hits, key=lambda hit: (-hit.score, str(hit.record.memory_id)))[:limit]

    async def list_records(
        self,
        scope: MemoryScope,
        layer: MemoryLayer,
        *,
        metadata_key: str,
        metadata_value: str,
        now: datetime,
        limit: int = 100,
    ) -> list[DurableMemoryRecord]:
        """List exact-scope records for deterministic promotion policies."""
        await self._ensure_collection()
        from qdrant_client.http.models import (
            FieldCondition,
            Filter,
            MatchValue,
            Range,
        )

        records, _ = await self.client.scroll(
            collection_name=self.collection,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="repository_id",
                        match=MatchValue(value=scope.repository_id),
                    ),
                    FieldCondition(
                        key="revision", match=MatchValue(value=scope.revision)
                    ),
                    FieldCondition(key="layer", match=MatchValue(value=layer.value)),
                    FieldCondition(key="verified", match=MatchValue(value=True)),
                    FieldCondition(
                        key=f"metadata.{metadata_key}",
                        match=MatchValue(value=metadata_value),
                    ),
                    FieldCondition(
                        key="expires_at_epoch", range=Range(gt=now.timestamp())
                    ),
                ]
            ),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        result: list[DurableMemoryRecord] = []
        for point in records:
            record = DurableMemoryRecord.model_validate(point.payload)
            if (
                not _scope_matches(record.scope, scope)
                or record.layer != layer
                or not record.verified
                or record.expires_at <= now
                or record.metadata.get(metadata_key) != metadata_value
            ):
                logger.error(
                    "memory_scope_invariant_violation",
                    memory_id=str(record.memory_id),
                    operation="list_records",
                )
                continue
            result.append(record)
        return sorted(result, key=lambda item: (item.created_at, str(item.memory_id)))

    async def close(self) -> None:
        await self.client.close()


def _scope_matches(candidate: MemoryScope, requested: MemoryScope) -> bool:
    return (
        candidate.repository_id == requested.repository_id
        and candidate.revision == requested.revision
    )


def _rank_score(
    record: DurableMemoryRecord, similarity: float, now: datetime
) -> float:
    age_days = max(0.0, (now - record.created_at).total_seconds() / 86_400)
    freshness = math.exp(-age_days / 90.0)
    return round(min(1.0, 0.75 * similarity + 0.15 * record.confidence + 0.10 * freshness), 6)


class InMemoryMemoryStore:
    """Deterministic store used for unit tests and local domain validation."""

    def __init__(self) -> None:
        self.records: dict[str, DurableMemoryRecord] = {}

    async def upsert(self, records: list[DurableMemoryRecord]) -> None:
        for record in records:
            self.records[str(record.memory_id)] = record

    async def search(
        self,
        query: str,
        scope: MemoryScope,
        layers: list[MemoryLayer],
        *,
        limit: int,
        min_similarity: float,
        now: datetime,
    ) -> list[MemoryHit]:
        query_terms = set(query.lower().split())
        hits: list[MemoryHit] = []
        for record in self.records.values():
            if (
                record.layer not in layers
                or not _scope_matches(record.scope, scope)
                or record.expires_at <= now
            ):
                continue
            terms = set(record.content.lower().split())
            similarity = len(query_terms & terms) / max(1, len(query_terms | terms))
            if similarity < min_similarity:
                continue
            hits.append(
                MemoryHit(
                    record=record,
                    similarity=similarity,
                    score=_rank_score(record, similarity, now),
                )
            )
        return sorted(hits, key=lambda hit: (-hit.score, str(hit.record.memory_id)))[:limit]

    async def list_records(
        self,
        scope: MemoryScope,
        layer: MemoryLayer,
        *,
        metadata_key: str,
        metadata_value: str,
        now: datetime,
        limit: int = 100,
    ) -> list[DurableMemoryRecord]:
        records = [
            record
            for record in self.records.values()
            if record.layer == layer
            and _scope_matches(record.scope, scope)
            and record.expires_at > now
            and record.metadata.get(metadata_key) == metadata_value
        ]
        return sorted(records, key=lambda item: (item.created_at, str(item.memory_id)))[:limit]

    async def close(self) -> None:
        return None
