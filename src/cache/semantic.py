"""Allowlisted semantic cache for read-only summarization/classification only."""

from __future__ import annotations

import hashlib
import time
from typing import TYPE_CHECKING
from uuid import uuid5, NAMESPACE_URL
import asyncio

import structlog

from src.core.model_routing import ModelRole
from src.core.models import LLMResponse

if TYPE_CHECKING:
    from src.core.config import Settings
    from src.core.llm import LLMProvider

logger = structlog.get_logger(__name__)


class SemanticInferenceCache:
    """Shared Qdrant cache with mandatory workload and namespace filters."""

    _SAFE_ROLES = {ModelRole.SUMMARIZATION, ModelRole.CLASSIFICATION}

    def __init__(self, settings: "Settings", llm: "LLMProvider") -> None:
        from qdrant_client import AsyncQdrantClient

        self.settings = settings
        self.llm = llm
        self.collection = settings.semantic_cache_collection
        self.client = AsyncQdrantClient(url=settings.qdrant_url)
        self._ready = False
        self._ready_lock = asyncio.Lock()
        self.hits = 0
        self.misses = 0

    async def _ensure_collection(self) -> None:
        if self._ready:
            return
        async with self._ready_lock:
            if self._ready:
                return
            from qdrant_client.http.models import Distance, VectorParams
            try:
                info = await self.client.get_collection(self.collection)
                configured = info.config.params.vectors
                size = getattr(configured, "size", None)
                if size is not None and size != self.settings.embedding_dimension:
                    raise ValueError("Semantic cache embedding dimension mismatch")
            except ValueError:
                raise
            except Exception:
                await self.client.create_collection(
                    collection_name=self.collection,
                    vectors_config=VectorParams(size=self.settings.embedding_dimension, distance=Distance.COSINE),
                )
            self._ready = True

    async def get(
        self,
        *,
        role: ModelRole,
        model: str,
        prompt_version: str,
        query: str,
        repository_id: str | None,
        revision: str | None,
    ) -> LLMResponse | None:
        if (
            not self.settings.semantic_cache_enabled or role not in self._SAFE_ROLES
            or not repository_id or not revision
        ):
            return None
        try:
            await self._ensure_collection()
            vector = (await self.llm.embed([query]))[0]
            from qdrant_client.http.models import FieldCondition, Filter, MatchValue, Range

            namespace = _namespace(role, model, prompt_version, repository_id, revision)
            response = await self.client.query_points(
                collection_name=self.collection,
                query=vector,
                query_filter=Filter(
                    must=[
                        FieldCondition(
                            key="namespace", match=MatchValue(value=namespace)
                        ),
                        FieldCondition(
                            key="expires_at", range=Range(gt=time.time())
                        ),
                    ]
                ),
                limit=1,
                score_threshold=self.settings.semantic_cache_threshold,
                with_payload=True,
            )
            if not response.points:
                self.misses += 1
                return None
            payload = response.points[0].payload or {}
            cached = LLMResponse.model_validate(payload.get("response"))
            if cached.tool_calls:
                return None
            self.hits += 1
            return cached
        except Exception as exc:
            self.misses += 1
            logger.warning(
                "semantic_inference_cache_read_failed",
                error_type=type(exc).__name__,
            )
            return None

    async def set(
        self,
        *,
        role: ModelRole,
        model: str,
        prompt_version: str,
        query: str,
        response: LLMResponse,
        repository_id: str | None,
        revision: str | None,
    ) -> bool:
        if (
            not self.settings.semantic_cache_enabled
            or role not in self._SAFE_ROLES
            or response.tool_calls
            or not repository_id
            or not revision
        ):
            return False
        try:
            await self._ensure_collection()
            vector = (await self.llm.embed([query]))[0]
            namespace = _namespace(role, model, prompt_version, repository_id, revision)
            identity = hashlib.sha256(f"{namespace}\0{query}".encode()).hexdigest()
            from qdrant_client.http.models import PointStruct

            await self.client.upsert(
                collection_name=self.collection,
                points=[
                    PointStruct(
                        id=str(uuid5(NAMESPACE_URL, identity)),
                        vector=vector,
                        payload={
                            "namespace": namespace,
                            "query_hash": identity,
                            "expires_at": time.time()
                            + self.settings.semantic_cache_ttl_seconds,
                            "response": response.model_dump(mode="json"),
                        },
                    )
                ],
                wait=True,
            )
            return True
        except Exception as exc:
            logger.warning(
                "semantic_inference_cache_write_failed",
                error_type=type(exc).__name__,
            )
            return False

    async def close(self) -> None:
        await self.client.close()


def _namespace(
    role: ModelRole,
    model: str,
    prompt_version: str,
    repository_id: str | None,
    revision: str | None,
) -> str:
    raw = "\0".join(
        [
            role.value,
            model,
            prompt_version,
            repository_id or "missing",
            revision or "missing",
        ]
    )
    return hashlib.sha256(raw.encode()).hexdigest()


# Old task-result cache name intentionally removed: lifecycle results, review
# approvals, test evidence, artifacts, and generated code are never semantic-cacheable.
