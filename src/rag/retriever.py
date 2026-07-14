"""Fail-closed hybrid repository retrieval with transparent deterministic reranking."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Literal, TYPE_CHECKING

import structlog
from qdrant_client import QdrantClient
from qdrant_client.http.models import Document, FieldCondition, Filter, MatchValue

from src.core.config import Settings
from src.core.models import RAGContext, RetrievalDiagnostics, RetrievalHit
from src.rag.lexical import LEXICAL_TOKENIZER_VERSION, code_tokens, lexical_document
from src.rag.repository_index import repository_index_signature

if TYPE_CHECKING:
    from src.core.database import Database
    from src.core.llm import LLMProvider

logger = structlog.get_logger(__name__)
RETRIEVAL_VERSION = "3"
RERANKER_VERSION = "code-relevance-v2"
RETRIEVAL_QUERY_MAX_CHARS = 4000
RetrievalStrategy = Literal["dense", "hybrid", "hybrid_rerank"]


@dataclass
class _Candidate:
    point_id: str
    payload: dict[str, Any]
    dense_rank: int | None = None
    sparse_rank: int | None = None
    dense_score: float | None = None
    sparse_score: float | None = None
    fused_score: float = 0.0
    rerank_score: float = 0.0
    features: dict[str, float] = field(default_factory=dict)


class RAGRetriever:
    """Retrieve dense + BM25 candidates from one immutable snapshot only."""

    def __init__(
        self,
        settings: Settings,
        llm_provider: "LLMProvider",
        db: "Database | None" = None,
    ) -> None:
        self.settings = settings
        self.llm = llm_provider
        self.db = db
        self.client = QdrantClient(url=settings.qdrant_url)
        self.client.set_sparse_model(settings.rag_sparse_model, lazy_load=True)
        self._redis: Any = None

    async def _get_redis(self) -> Any:
        if self._redis is not None:
            return self._redis
        try:
            import redis.asyncio as aioredis

            self._redis = await aioredis.from_url(
                self.settings.redis_url, decode_responses=True
            )
            return self._redis
        except Exception as exc:
            logger.warning("redis_unavailable", error=str(exc))
            return None

    async def retrieve(
        self,
        query: str,
        n_results: int = 5,
        filter_language: str | None = None,
        *,
        repository_id: str | None = None,
        revision: str | None = None,
        strategy: RetrievalStrategy = "hybrid_rerank",
        chunking_strategy: Literal["ast", "line"] = "line",
        candidate_count: int | None = None,
        use_cache: bool = True,
    ) -> RAGContext:
        started = time.perf_counter()
        bounded_query = _normalize_query(query)
        candidate_limit = max(
            n_results,
            min(candidate_count or self.settings.rag_candidate_count, 200),
        )
        if strategy not in {"dense", "hybrid", "hybrid_rerank"}:
            raise ValueError(f"Unsupported retrieval strategy: {strategy}")
        if not repository_id or not revision or len(revision) != 40 or self.db is None:
            logger.warning("rag_scope_missing_or_invalid")
            return _empty_context(
                strategy, started, ["missing_or_invalid_scope"], chunking_strategy
            )

        signature = repository_index_signature(self.settings, chunking_strategy)
        ready = await self.db.get_ready_repository_index(
            repository_id, revision, signature
        )
        if ready is None:
            logger.warning("rag_snapshot_not_ready", repository_id=repository_id)
            return _empty_context(
                strategy, started, ["snapshot_not_ready"], chunking_strategy
            )
        generation = ready["generation"]
        cache_key = _cache_key(
            query=bounded_query,
            n_results=n_results,
            language=filter_language,
            repository_id=repository_id,
            revision=revision,
            generation=generation,
            model=self.settings.ollama_embed_model,
            sparse_model=self.settings.rag_sparse_model,
            signature=signature,
            strategy=strategy,
            candidate_count=candidate_limit,
            rrf_k=self.settings.rag_rrf_k,
            reranker_enabled=self.settings.rag_reranker_enabled,
            diversity_per_file=self.settings.rag_diversity_per_file,
            chunking_strategy=chunking_strategy,
        )
        redis = await self._get_redis() if use_cache else None
        if redis:
            try:
                cached = await redis.get(cache_key)
                if cached:
                    context = RAGContext(**json.loads(cached))
                    if context.diagnostics:
                        context.diagnostics.cache_hit = True
                    return context
            except Exception as exc:
                logger.warning("rag_cache_read_failed", error=str(exc))

        scope_filter = _scope_filter(
            repository_id, revision, generation, filter_language
        )
        dense_task = asyncio.create_task(
            self._dense_candidates(bounded_query, candidate_limit, scope_filter)
        )
        sparse_task = (
            asyncio.create_task(
                self._sparse_candidates(bounded_query, candidate_limit, scope_filter)
            )
            if strategy != "dense"
            else None
        )
        dense_points, dense_ms, dense_error = await dense_task
        if sparse_task:
            sparse_points, sparse_ms, sparse_error = await sparse_task
        else:
            sparse_points, sparse_ms, sparse_error = [], 0.0, None
        errors = [error for error in (dense_error, sparse_error) if error]
        branches = [dense_points] + ([sparse_points] if sparse_task else [])
        if any(
            not _points_are_scoped(points, repository_id, revision, generation)
            for points in branches
        ):
            logger.error("qdrant_scope_invariant_violation")
            return _empty_context(
                strategy, started, ["scope_invariant_violation"], chunking_strategy
            )
        if not dense_points and not sparse_points:
            return _empty_context(
                strategy,
                started,
                errors or ["no_candidates"],
                chunking_strategy,
            )

        candidates = _rrf_candidates(
            dense_points, sparse_points, self.settings.rag_rrf_k
        )
        rerank_started = time.perf_counter()
        if strategy == "hybrid_rerank" and self.settings.rag_reranker_enabled:
            ordered = _rerank(
                bounded_query,
                candidates,
                diversity_per_file=self.settings.rag_diversity_per_file,
            )
        else:
            for candidate in candidates:
                candidate.rerank_score = candidate.fused_score
            ordered = sorted(
                candidates,
                key=lambda item: (-item.rerank_score, item.point_id),
            )
        rerank_ms = (time.perf_counter() - rerank_started) * 1000
        selected = ordered[: max(1, min(n_results, 20))]
        hits = [
            _to_hit(candidate, repository_id, revision, generation, rank)
            for rank, candidate in enumerate(selected, start=1)
        ]
        diagnostics = RetrievalDiagnostics(
            strategy=strategy,
            chunking_strategy=chunking_strategy,
            candidate_count=len(candidates),
            returned_count=len(hits),
            dense_latency_ms=dense_ms,
            sparse_latency_ms=sparse_ms,
            rerank_latency_ms=rerank_ms,
            total_latency_ms=(time.perf_counter() - started) * 1000,
            errors=errors,
        )
        context = RAGContext(
            chunks=[hit.text for hit in hits],
            sources=[hit.file_path for hit in hits],
            scores=[hit.rerank_score for hit in hits],
            hits=hits,
            diagnostics=diagnostics,
        )
        if redis:
            try:
                await redis.setex(
                    cache_key,
                    self.settings.rag_retrieval_cache_ttl_seconds,
                    json.dumps(context.model_dump()),
                )
            except Exception as exc:
                logger.warning("rag_cache_write_failed", error=str(exc))
        return context

    async def _dense_candidates(
        self, query: str, limit: int, scope_filter: Filter
    ) -> tuple[list[Any], float, str | None]:
        started = time.perf_counter()
        try:
            vectors = await self.llm.embed([query])
            if (
                len(vectors) != 1
                or len(vectors[0]) != self.settings.embedding_dimension
            ):
                raise ValueError("Query embedding cardinality or dimension mismatch")
            response = await asyncio.to_thread(
                self.client.query_points,
                collection_name=self.settings.qdrant_collection,
                query=vectors[0],
                using="dense",
                limit=limit,
                query_filter=scope_filter,
                with_payload=True,
            )
            return response.points, (time.perf_counter() - started) * 1000, None
        except Exception as exc:
            logger.warning("dense_retrieval_failed", error=str(exc))
            return (
                [],
                (time.perf_counter() - started) * 1000,
                f"dense:{type(exc).__name__}",
            )

    async def _sparse_candidates(
        self, query: str, limit: int, scope_filter: Filter
    ) -> tuple[list[Any], float, str | None]:
        started = time.perf_counter()
        try:
            response = await asyncio.to_thread(
                self.client.query_points,
                collection_name=self.settings.qdrant_collection,
                query=Document(
                    text=lexical_document(query), model=self.settings.rag_sparse_model
                ),
                using="bm25",
                limit=limit,
                query_filter=scope_filter,
                with_payload=True,
            )
            return response.points, (time.perf_counter() - started) * 1000, None
        except Exception as exc:
            logger.warning("sparse_retrieval_failed", error=str(exc))
            return (
                [],
                (time.perf_counter() - started) * 1000,
                f"sparse:{type(exc).__name__}",
            )

    async def retrieve_for_task(
        self,
        task_description: str,
        repository_id: str,
        revision: str,
        language: str | None = None,
    ) -> RAGContext:
        return await self.retrieve(
            query=f"code implementation for: {task_description.strip()}",
            n_results=8,
            filter_language=language,
            repository_id=repository_id,
            revision=revision,
        )


def _scope_filter(
    repository_id: str, revision: str, generation: str, language: str | None
) -> Filter:
    conditions = [
        FieldCondition(key="repository_id", match=MatchValue(value=repository_id)),
        FieldCondition(key="revision", match=MatchValue(value=revision)),
        FieldCondition(key="index_generation", match=MatchValue(value=generation)),
    ]
    if language:
        conditions.append(
            FieldCondition(key="language", match=MatchValue(value=language))
        )
    return Filter(must=conditions)


def _points_are_scoped(
    points: list[Any], repository_id: str, revision: str, generation: str
) -> bool:
    return all(
        (point.payload or {}).get("repository_id") == repository_id
        and (point.payload or {}).get("revision") == revision
        and (point.payload or {}).get("index_generation") == generation
        for point in points
    )


def _rrf_candidates(
    dense_points: list[Any], sparse_points: list[Any], rrf_k: int
) -> list[_Candidate]:
    candidates: dict[str, _Candidate] = {}
    for branch, points in (("dense", dense_points), ("sparse", sparse_points)):
        for rank, point in enumerate(points, start=1):
            point_id = str(
                getattr(point, "id", "")
                or hashlib.sha256(
                    json.dumps(point.payload or {}, sort_keys=True).encode()
                ).hexdigest()
            )
            candidate = candidates.setdefault(
                point_id, _Candidate(point_id=point_id, payload=point.payload or {})
            )
            candidate.fused_score += 1.0 / (rrf_k + rank)
            if branch == "dense":
                candidate.dense_rank = rank
                candidate.dense_score = float(point.score)
            else:
                candidate.sparse_rank = rank
                candidate.sparse_score = float(point.score)
    return list(candidates.values())


def _rerank(
    query: str, candidates: list[_Candidate], *, diversity_per_file: int
) -> list[_Candidate]:
    query_tokens = set(code_tokens(query))
    test_intent = bool(query_tokens & {"test", "pytest", "spec", "fixture"})
    for candidate in candidates:
        payload = candidate.payload
        symbol_tokens = set(code_tokens(str(payload.get("symbol") or "")))
        path_tokens = set(code_tokens(str(payload.get("file_path") or "")))
        text_tokens = set(code_tokens(str(payload.get("text") or "")))
        identifier_overlap = len(query_tokens & text_tokens) / max(1, len(query_tokens))
        symbol_overlap = len(query_tokens & symbol_tokens) / max(1, len(symbol_tokens))
        path_overlap = len(query_tokens & path_tokens) / max(1, len(query_tokens))
        structural = (
            1.0
            if payload.get("chunk_strategy")
            in {"python-ast", "tree-sitter-isolated", "tree-sitter"}
            else 0.0
        )
        path = str(payload.get("file_path") or "")
        source_file = 1.0 if path.startswith("src/") and not test_intent else 0.0
        test_file = (
            1.0
            if (path.startswith("tests/") or "/test" in path) and not test_intent
            else 0.0
        )
        candidate.features = {
            "identifier_overlap": identifier_overlap,
            "symbol_overlap": symbol_overlap,
            "path_overlap": path_overlap,
            "structural": structural,
            "source_file": source_file,
            "test_file": test_file,
        }
        candidate.rerank_score = (
            candidate.fused_score
            + 0.03 * identifier_overlap
            + 0.08 * symbol_overlap
            + 0.02 * path_overlap
            + 0.01 * structural
            + 0.015 * source_file
            - 0.015 * test_file
        )
    ranked = sorted(
        candidates,
        key=lambda item: (
            -item.rerank_score,
            str(item.payload.get("file_path", "")),
            int(item.payload.get("start_line", 0)),
            item.point_id,
        ),
    )
    selected: list[_Candidate] = []
    file_counts: dict[str, int] = {}
    seen_ranges: set[tuple[str, int, int]] = set()
    for candidate in ranked:
        path = str(candidate.payload.get("file_path", ""))
        identity = (
            path,
            int(candidate.payload.get("start_line", 0)),
            int(candidate.payload.get("end_line", 0)),
        )
        if identity in seen_ranges or file_counts.get(path, 0) >= diversity_per_file:
            continue
        seen_ranges.add(identity)
        file_counts[path] = file_counts.get(path, 0) + 1
        selected.append(candidate)
    return selected


def _to_hit(
    candidate: _Candidate,
    repository_id: str,
    revision: str,
    generation: str,
    rank: int,
) -> RetrievalHit:
    payload = candidate.payload
    return RetrievalHit(
        repository_id=repository_id,
        revision=revision,
        generation=generation,
        file_path=str(payload.get("file_path", "unknown")),
        text=str(payload.get("text", "")),
        start_line=max(1, int(payload.get("start_line", 1))),
        end_line=max(1, int(payload.get("end_line", 1))),
        symbol=payload.get("symbol"),
        node_type=payload.get("node_type"),
        chunk_strategy=str(payload.get("chunk_strategy", "unknown")),
        rank=rank,
        dense_rank=candidate.dense_rank,
        sparse_rank=candidate.sparse_rank,
        dense_score=candidate.dense_score,
        sparse_score=candidate.sparse_score,
        fused_score=candidate.fused_score,
        rerank_score=candidate.rerank_score,
    )


def _empty_context(
    strategy: str,
    started: float,
    errors: list[str] | None = None,
    chunking_strategy: str = "line",
) -> RAGContext:
    return RAGContext(
        chunks=[],
        sources=[],
        scores=[],
        diagnostics=RetrievalDiagnostics(
            strategy=strategy,
            chunking_strategy=chunking_strategy,
            candidate_count=0,
            returned_count=0,
            total_latency_ms=(time.perf_counter() - started) * 1000,
            errors=errors or [],
        ),
    )


def _cache_key(
    *,
    query: str,
    n_results: int,
    language: str | None,
    repository_id: str,
    revision: str,
    generation: str,
    model: str,
    sparse_model: str = "Qdrant/bm25",
    signature: str,
    strategy: str = "hybrid_rerank",
    candidate_count: int = 30,
    rrf_k: int = 60,
    reranker_enabled: bool = True,
    diversity_per_file: int = 3,
    chunking_strategy: str = "line",
) -> str:
    normalized_query = _normalize_query(query).casefold()
    raw = "|".join(
        (
            repository_id,
            revision,
            generation,
            signature,
            model,
            sparse_model,
            RETRIEVAL_VERSION,
            LEXICAL_TOKENIZER_VERSION,
            RERANKER_VERSION,
            strategy,
            chunking_strategy,
            str(n_results),
            str(candidate_count),
            str(rrf_k),
            str(reranker_enabled),
            str(diversity_per_file),
            language or "",
            hashlib.sha256(normalized_query.encode()).hexdigest(),
        )
    )
    return "rag:v3:" + hashlib.sha256(raw.encode()).hexdigest()


def _normalize_query(query: str) -> str:
    return " ".join(query.split())[:RETRIEVAL_QUERY_MAX_CHARS]
