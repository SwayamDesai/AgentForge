"""Atomic, revision-scoped repository indexing with content-addressed embeddings."""

from __future__ import annotations

import asyncio
import hashlib
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, TYPE_CHECKING
from uuid import NAMESPACE_URL, uuid5

import structlog
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    Document,
    FieldCondition,
    Filter,
    MatchValue,
    Modifier,
    PayloadSchemaType,
    PointStruct,
    SparseVectorParams,
    VectorParams,
)

from src.core.config import Settings
from src.rag.chunking import CHUNKER_VERSION, CodeChunker
from src.rag.lexical import LEXICAL_TOKENIZER_VERSION, lexical_document
from src.repository.intelligence import (
    EXCLUSION_POLICY_VERSION,
    EXPLORER_VERSION,
    RepositoryExplorer,
    RepositoryMap,
)

if TYPE_CHECKING:
    from src.core.database import Database
    from src.core.llm import LLMProvider

logger = structlog.get_logger(__name__)

INDEX_SCHEMA_VERSION = "3"
NORMALIZATION_VERSION = "1"
RAG_ELIGIBILITY_VERSION = "1"
_INDEX_LOCKS: dict[str, asyncio.Lock] = {}
_RAG_TEXT_NAMES = {
    "README.md",
    "README.rst",
    "README.txt",
    "pyproject.toml",
    "requirements.txt",
    "package.json",
    "go.mod",
    "Cargo.toml",
}
_RAG_EXCLUDED_NAMES = {
    "uv.lock",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "go.sum",
    "Cargo.lock",
}
_SOURCE_LANGUAGES = {
    "python",
    "javascript",
    "typescript",
    "go",
    "rust",
    "java",
    "ruby",
    "c",
    "cpp",
    "csharp",
    "swift",
    "kotlin",
    "scala",
    "shell",
    "sql",
}


class RepositoryIndexingPipeline:
    """Prepare, verify, and atomically publish an immutable snapshot index."""

    def __init__(
        self,
        settings: Settings,
        llm: "LLMProvider",
        db: "Database",
        *,
        chunking_strategy: Literal["ast", "line"] = "line",
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.db = db
        self.client = QdrantClient(url=settings.qdrant_url)
        self.embedding_collection = f"{settings.qdrant_collection}_embedding_cache_v1"
        self._initialize_storage()
        self.explorer = RepositoryExplorer()
        self.chunking_strategy = chunking_strategy
        self.chunker = CodeChunker(mode=chunking_strategy)

    @classmethod
    def initialize_schema(cls, settings: Settings) -> None:
        """Create and validate retrieval collections without model/database dependencies."""
        instance = cls.__new__(cls)
        instance.settings = settings
        instance.client = QdrantClient(url=settings.qdrant_url)
        instance.embedding_collection = (
            f"{settings.qdrant_collection}_embedding_cache_v1"
        )
        instance._initialize_storage()

    def _initialize_storage(self) -> None:
        self._validate_server_version()
        self.client.set_sparse_model(self.settings.rag_sparse_model, lazy_load=True)
        self._ensure_collections()

    @property
    def index_signature(self) -> str:
        return repository_index_signature(self.settings, self.chunking_strategy)

    async def index_repository(
        self, root: Path, repository_id: str, revision: str
    ) -> dict[str, Any]:
        """Index one exact worktree and return its manifest and measurable stats."""
        if len(revision) != 40:
            raise ValueError("Repository revision must be a full 40-character Git SHA")
        key = f"{repository_id}:{revision}:{self.index_signature}"
        process_lock = _INDEX_LOCKS.setdefault(key, asyncio.Lock())
        async with process_lock, self._distributed_lock(key):
            ready = await self.db.get_ready_repository_index(
                repository_id, revision, self.index_signature
            )
            if (
                ready
                and await self._published_count(ready["generation"])
                == ready["point_count"]
            ):
                return {**ready, "cache_hit": True}

            started = time.monotonic()
            repository_map = await asyncio.to_thread(
                self.explorer.explore, root, repository_id, revision
            )
            generation = self._generation(repository_id, revision)
            prepared, rag_skips = await asyncio.to_thread(
                self._prepare_chunks, root, repository_map
            )
            (
                vectors,
                embedded,
                reused,
                embedding_batches,
            ) = await self._resolve_embeddings(prepared)
            if len(vectors) != len(prepared):
                raise ValueError("Embedding cardinality does not match prepared chunks")

            points: list[PointStruct] = []
            for item, vector in zip(prepared, vectors, strict=True):
                if len(vector) != self.settings.embedding_dimension:
                    raise ValueError(
                        f"Embedding dimension {len(vector)} does not match configured "
                        f"dimension {self.settings.embedding_dimension}"
                    )
                identity = "|".join(
                    (
                        repository_id,
                        revision,
                        generation,
                        item["file_path"],
                        item["chunk_hash"],
                        str(item["start_line"]),
                        str(item["end_line"]),
                    )
                )
                payload = {
                    **item,
                    "repository_id": repository_id,
                    "revision": revision,
                    "index_generation": generation,
                    "index_schema_version": INDEX_SCHEMA_VERSION,
                    "chunker_version": CHUNKER_VERSION,
                    "embedding_model": self.settings.ollama_embed_model,
                    "sparse_model": self.settings.rag_sparse_model,
                    "lexical_tokenizer_version": LEXICAL_TOKENIZER_VERSION,
                }
                sparse_text = lexical_document(
                    item["text"],
                    path=item["file_path"],
                    symbol=item.get("symbol"),
                )
                points.append(
                    PointStruct(
                        id=str(uuid5(NAMESPACE_URL, identity)),
                        vector={
                            "dense": vector,
                            "bm25": Document(
                                text=sparse_text,
                                model=self.settings.rag_sparse_model,
                            ),
                        },
                        payload=payload,
                    )
                )

            upsert_batches = await self._upsert_batches(
                self.settings.qdrant_collection,
                points,
                self.settings.qdrant_upsert_batch_size,
            )
            actual_count = await self._published_count(generation)
            if actual_count != len(points):
                raise RuntimeError(
                    f"Index verification failed: expected {len(points)} points, found {actual_count}"
                )
            stats = {
                "chunking_strategy": self.chunking_strategy,
                "files": len(repository_map.files),
                "skipped_files": len(repository_map.skipped_files),
                "rag_eligible_files": len({item["file_path"] for item in prepared}),
                "rag_excluded_files": len(rag_skips),
                "rag_exclusion_reasons": dict(sorted(rag_skips.items())),
                "chunks": len(points),
                "embedded_chunks": embedded,
                "reused_embeddings": reused,
                "embedding_batches": embedding_batches,
                "upsert_batches": upsert_batches,
                "duration_ms": round((time.monotonic() - started) * 1000),
            }
            await self.db.publish_repository_index(
                generation=generation,
                repository_id=repository_id,
                revision=revision,
                index_signature=self.index_signature,
                point_count=len(points),
                manifest=repository_map.model_dump(mode="json"),
                stats=stats,
            )
            return {
                "generation": generation,
                "repository_id": repository_id,
                "revision": revision,
                "index_signature": self.index_signature,
                "point_count": len(points),
                "manifest": repository_map.model_dump(mode="json"),
                "stats": stats,
                "cache_hit": False,
            }

    def _prepare_chunks(
        self, root: Path, repository_map: RepositoryMap
    ) -> tuple[list[dict[str, Any]], dict[str, str]]:
        prepared: list[dict[str, Any]] = []
        skipped: dict[str, str] = {}
        for file in repository_map.files:
            reason = _rag_exclusion_reason(file.path, file.language)
            if reason:
                skipped[file.path] = reason
                continue
            text = (root / file.path).read_text(encoding="utf-8", errors="replace")
            for chunk in self.chunker.chunk(text, file.path):
                content = chunk["content"]
                chunk_hash = hashlib.sha256(content.encode()).hexdigest()
                prepared.append(
                    {
                        "text": content,
                        "file_path": file.path,
                        "file_hash": file.content_hash,
                        "chunk_hash": chunk_hash,
                        **chunk["metadata"],
                    }
                )
        return prepared, skipped

    @asynccontextmanager
    async def _distributed_lock(self, identity: str):
        """Use the database lock in production; test doubles remain process-local."""
        if getattr(self.db, "supports_distributed_index_lock", False) is True:
            async with self.db.repository_index_lock(identity):
                yield
            return
        yield

    async def _resolve_embeddings(
        self, chunks: list[dict[str, Any]]
    ) -> tuple[list[list[float]], int, int, int]:
        if not chunks:
            return [], 0, 0, 0
        ids = [self._embedding_id(item["chunk_hash"]) for item in chunks]
        cached: dict[str, list[float]] = {}
        for batch in _batches(ids, self.settings.qdrant_upsert_batch_size):
            records = await asyncio.to_thread(
                self.client.retrieve,
                collection_name=self.embedding_collection,
                ids=batch,
                with_vectors=True,
                with_payload=False,
            )
            for record in records:
                vector = record.vector
                if isinstance(vector, list):
                    cached[str(record.id)] = [float(value) for value in vector]

        missing_by_id: dict[str, str] = {}
        for point_id, item in zip(ids, chunks, strict=True):
            if point_id not in cached:
                missing_by_id.setdefault(point_id, item["text"])

        embedding_batches = 0
        cache_points: list[PointStruct] = []
        missing_items = list(missing_by_id.items())
        for batch in _batches(missing_items, self.settings.embedding_batch_size):
            vectors = await self.llm.embed([text for _, text in batch])
            embedding_batches += 1
            if len(vectors) != len(batch):
                raise ValueError(
                    "Embedding provider returned the wrong number of vectors"
                )
            for (point_id, _text), vector in zip(batch, vectors, strict=True):
                if len(vector) != self.settings.embedding_dimension:
                    raise ValueError(
                        "Embedding provider returned an unexpected vector dimension"
                    )
                cached[point_id] = vector
                cache_points.append(
                    PointStruct(
                        id=point_id,
                        vector=vector,
                        payload={
                            "embedding_model": self.settings.ollama_embed_model,
                            "normalization_version": NORMALIZATION_VERSION,
                        },
                    )
                )
        await self._upsert_batches(
            self.embedding_collection,
            cache_points,
            self.settings.qdrant_upsert_batch_size,
        )
        return (
            [cached[point_id] for point_id in ids],
            len(missing_by_id),
            len(chunks) - len(missing_by_id),
            embedding_batches,
        )

    async def _upsert_batches(
        self, collection: str, points: list[PointStruct], batch_size: int
    ) -> int:
        count = 0
        for batch in _batches(points, batch_size):
            for attempt in range(3):
                try:
                    await asyncio.to_thread(
                        self.client.upsert,
                        collection_name=collection,
                        points=batch,
                        wait=True,
                    )
                    count += 1
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(0.1 * (2**attempt))
        return count

    async def _published_count(self, generation: str) -> int:
        response = await asyncio.to_thread(
            self.client.count,
            collection_name=self.settings.qdrant_collection,
            count_filter=Filter(
                must=[
                    FieldCondition(
                        key="index_generation", match=MatchValue(value=generation)
                    )
                ]
            ),
            exact=True,
        )
        return int(response.count)

    def _generation(self, repository_id: str, revision: str) -> str:
        return hashlib.sha256(
            f"{repository_id}:{revision}:{self.index_signature}".encode()
        ).hexdigest()[:32]

    def _embedding_id(self, chunk_hash: str) -> str:
        identity = "|".join(
            (
                chunk_hash,
                self.settings.ollama_embed_model,
                str(self.settings.embedding_dimension),
                NORMALIZATION_VERSION,
            )
        )
        return str(uuid5(NAMESPACE_URL, identity))

    def _ensure_collections(self) -> None:
        existing = {item.name for item in self.client.get_collections().collections}
        code_collection = self.settings.qdrant_collection
        if code_collection not in existing:
            self.client.create_collection(
                collection_name=code_collection,
                vectors_config={
                    "dense": VectorParams(
                        size=self.settings.embedding_dimension,
                        distance=Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "bm25": SparseVectorParams(modifier=Modifier.IDF)
                },
            )
        else:
            info = self.client.get_collection(code_collection)
            vectors = info.config.params.vectors
            sparse_vectors = getattr(info.config.params, "sparse_vectors", None) or {}
            dense = vectors.get("dense") if isinstance(vectors, dict) else None
            sparse = (
                sparse_vectors.get("bm25") if isinstance(sparse_vectors, dict) else None
            )
            if (
                dense is None
                or dense.size != self.settings.embedding_dimension
                or str(dense.distance).lower() not in {"cosine", "distance.cosine"}
                or sparse is None
                or str(getattr(sparse, "modifier", "")).lower()
                not in {"idf", "modifier.idf"}
            ):
                raise RuntimeError(
                    f"Qdrant collection {code_collection!r} lacks the compatible named "
                    "dense + BM25/IDF schema; migrate to a versioned collection"
                )

        if self.embedding_collection not in existing:
            self.client.create_collection(
                collection_name=self.embedding_collection,
                vectors_config=VectorParams(
                    size=self.settings.embedding_dimension, distance=Distance.COSINE
                ),
            )
        else:
            info = self.client.get_collection(self.embedding_collection)
            configured = info.config.params.vectors
            if getattr(
                configured, "size", None
            ) != self.settings.embedding_dimension or str(
                getattr(configured, "distance", "")
            ).lower() not in {"cosine", "distance.cosine"}:
                raise RuntimeError(
                    f"Qdrant collection {self.embedding_collection!r} is incompatible; "
                    "migrate to a versioned collection"
                )
        for field in (
            "repository_id",
            "revision",
            "index_generation",
            "language",
            "file_path",
            "file_hash",
            "chunk_hash",
        ):
            try:
                self.client.create_payload_index(
                    collection_name=self.settings.qdrant_collection,
                    field_name=field,
                    field_schema=PayloadSchemaType.KEYWORD,
                )
            except Exception as exc:
                if "already exists" not in str(exc).lower():
                    logger.warning(
                        "qdrant_payload_index_warning", field=field, error=str(exc)
                    )

    def _validate_server_version(self) -> None:
        """Fail clearly when the server predates sparse-vector IDF support."""
        info = self.client.info()
        version = getattr(info, "version", None)
        if not isinstance(version, str):
            return
        match = re.match(r"^(\d+)\.(\d+)\.(\d+)", version)
        if match and tuple(map(int, match.groups())) < (1, 10, 0):
            raise RuntimeError(
                f"Qdrant {version} is unsupported; use the pinned Qdrant v1.17.1 "
                "image for named sparse vectors with IDF"
            )


def _batches(items: list[Any], size: int) -> list[list[Any]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def repository_index_signature(
    settings: Settings, chunking_strategy: Literal["ast", "line"] = "line"
) -> str:
    raw = "|".join(
        (
            INDEX_SCHEMA_VERSION,
            CHUNKER_VERSION,
            chunking_strategy,
            EXPLORER_VERSION,
            EXCLUSION_POLICY_VERSION,
            RAG_ELIGIBILITY_VERSION,
            LEXICAL_TOKENIZER_VERSION,
            settings.qdrant_collection,
            settings.ollama_embed_model,
            settings.rag_sparse_model,
            str(settings.embedding_dimension),
            NORMALIZATION_VERSION,
        )
    )
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def _rag_exclusion_reason(path: str, language: str) -> str | None:
    """Return why a mapped file is intentionally excluded from embeddings."""
    name = Path(path).name
    lower_path = path.casefold()
    if name in _RAG_EXCLUDED_NAMES:
        return "lockfile"
    if any(
        part in lower_path
        for part in (".min.js", ".min.css", "/snapshots/", "/__snapshots__/")
    ):
        return "generated-or-snapshot"
    if language in _SOURCE_LANGUAGES or name in _RAG_TEXT_NAMES:
        return None
    if language == "markdown" and name.casefold().startswith("readme"):
        return None
    return "unsupported-for-rag"
