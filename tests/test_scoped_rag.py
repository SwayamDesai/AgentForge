"""Snapshot isolation, batching, cache reuse, and publication tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.core.config import Settings
from src.rag.repository_index import RepositoryIndexingPipeline, _rag_exclusion_reason
from src.rag.retriever import (
    RAGRetriever,
    _cache_key,
    _rerank,
    _rrf_candidates,
)
from src.repository.intelligence import RepositoryMap


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        workspace_dir=tmp_path / "workspace",
        repository_roots=[tmp_path],
        embedding_batch_size=2,
        qdrant_upsert_batch_size=2,
        memory_enabled=False,
    )


def _pipeline(
    tmp_path: Path,
) -> tuple[RepositoryIndexingPipeline, MagicMock, MagicMock, MagicMock]:
    settings = _settings(tmp_path)
    llm = MagicMock()
    llm.embed = AsyncMock(side_effect=lambda texts: [[0.1] * 768 for _ in texts])
    db = MagicMock()
    db.get_ready_repository_index = AsyncMock(return_value=None)
    db.publish_repository_index = AsyncMock()
    with patch("src.rag.repository_index.QdrantClient") as client_class:
        client = client_class.return_value
        client.get_collections.return_value = SimpleNamespace(collections=[])
        client.retrieve.return_value = []
        client.count.return_value = SimpleNamespace(count=5)
        pipeline = RepositoryIndexingPipeline(
            settings, llm, db, chunking_strategy="ast"
        )
    pipeline.client = client
    return pipeline, client, llm, db


def _map(files: list[dict]) -> dict:
    return {
        "repository_id": "repo-1234567890123456",
        "revision": "a" * 40,
        "languages": [{"language": "python", "files": 1, "bytes": 100}],
        "manifests": [],
        "dependencies": [],
        "entry_points": [],
        "tests": {"files": [], "frameworks": [], "config_files": [], "commands": []},
        "components": [],
        "important_files": [],
        "files": files,
        "skipped_files": [],
        "warnings": [],
    }


@pytest.mark.asyncio
async def test_batches_embeddings_and_upserts_then_publishes(tmp_path: Path) -> None:
    pipeline, client, llm, db = _pipeline(tmp_path)
    root = tmp_path / "repo"
    root.mkdir()
    content = "\n".join(f"def f{i}():\n    return {i}" for i in range(5))
    path = root / "main.py"
    path.write_text(content)
    import hashlib

    manifest = _map(
        [
            {
                "path": "main.py",
                "content_hash": hashlib.sha256(content.encode()).hexdigest(),
                "size_bytes": len(content),
                "language": "python",
            }
        ]
    )
    pipeline.explorer.explore = MagicMock(return_value=RepositoryMap(**manifest))
    client.count.return_value = SimpleNamespace(count=5)

    result = await pipeline.index_repository(
        root, manifest["repository_id"], manifest["revision"]
    )

    assert result["stats"]["chunks"] == 5
    assert result["stats"]["embedded_chunks"] == 5
    assert llm.embed.await_count == 3
    assert result["stats"]["embedding_batches"] == 3
    assert result["stats"]["upsert_batches"] == 3
    db.publish_repository_index.assert_awaited_once()
    code_upserts = [
        call
        for call in client.upsert.call_args_list
        if call.kwargs["collection_name"] == pipeline.settings.qdrant_collection
    ]
    assert len(code_upserts) == 3
    for call in code_upserts:
        for point in call.kwargs["points"]:
            assert point.payload["repository_id"] == manifest["repository_id"]
            assert point.payload["revision"] == manifest["revision"]
            assert set(point.vector) == {"dense", "bm25"}
            assert point.vector["bm25"].model == pipeline.settings.rag_sparse_model
            assert point.payload["lexical_tokenizer_version"]


@pytest.mark.asyncio
async def test_embedding_cache_reuses_unchanged_chunks(tmp_path: Path) -> None:
    pipeline, client, llm, _db = _pipeline(tmp_path)
    chunks = [
        {"text": "same", "chunk_hash": "1" * 64},
        {"text": "same", "chunk_hash": "1" * 64},
    ]
    point_id = pipeline._embedding_id("1" * 64)
    client.retrieve.side_effect = lambda **kwargs: [
        SimpleNamespace(id=point_id, vector=[0.2] * 768)
    ]
    vectors, embedded, reused, batches = await pipeline._resolve_embeddings(chunks)
    assert len(vectors) == 2
    assert embedded == 0 and reused == 2 and batches == 0
    llm.embed.assert_not_awaited()


@pytest.mark.asyncio
async def test_cardinality_failure_never_publishes(tmp_path: Path) -> None:
    pipeline, _client, llm, db = _pipeline(tmp_path)
    llm.embed = AsyncMock(return_value=[])
    with pytest.raises(ValueError, match="wrong number"):
        await pipeline._resolve_embeddings([{"text": "x", "chunk_hash": "2" * 64}])
    db.publish_repository_index.assert_not_awaited()


@pytest.mark.asyncio
async def test_retrieval_requires_scope_and_filters_exact_snapshot(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    llm = MagicMock()
    llm.embed = AsyncMock(return_value=[[0.1] * 768])
    db = MagicMock()
    db.get_ready_repository_index = AsyncMock(return_value={"generation": "gen-1"})
    with patch("src.rag.retriever.QdrantClient") as client_class:
        client = client_class.return_value
        client.query_points.return_value = SimpleNamespace(
            points=[
                SimpleNamespace(
                    payload={
                        "repository_id": "repo-a",
                        "revision": "a" * 40,
                        "index_generation": "gen-1",
                        "text": "code",
                        "file_path": "src/a.py",
                    },
                    score=0.9,
                )
            ]
        )
        retriever = RAGRetriever(settings, llm, db)
    redis = MagicMock()
    redis.get = AsyncMock(return_value=None)
    redis.setex = AsyncMock()
    retriever._redis = redis

    missing = await retriever.retrieve("query")
    result = await retriever.retrieve(
        "query", repository_id="repo-a", revision="a" * 40
    )
    assert missing.chunks == []
    assert result.sources == ["src/a.py"]
    conditions = client.query_points.call_args.kwargs["query_filter"].must
    assert {condition.key for condition in conditions} == {
        "repository_id",
        "revision",
        "index_generation",
    }
    assert {call.kwargs["using"] for call in client.query_points.call_args_list} == {
        "dense",
        "bm25",
    }
    for call in client.query_points.call_args_list:
        branch_conditions = call.kwargs["query_filter"].must
        assert {condition.key for condition in branch_conditions} == {
            "repository_id",
            "revision",
            "index_generation",
        }


def test_retrieval_cache_key_changes_for_every_scope_dimension() -> None:
    base = dict(
        query="Find parser",
        n_results=5,
        language=None,
        repository_id="repo-a",
        revision="a" * 40,
        generation="g1",
        model="embed-v1",
        signature="s1",
    )
    first = _cache_key(**base)
    assert first != _cache_key(**{**base, "revision": "b" * 40})
    assert first != _cache_key(**{**base, "repository_id": "repo-b"})
    assert first != _cache_key(**{**base, "generation": "g2"})
    assert first != _cache_key(**{**base, "model": "embed-v2"})
    assert first != _cache_key(**{**base, "strategy": "dense"})
    assert first != _cache_key(**{**base, "candidate_count": 60})
    assert first != _cache_key(**{**base, "rrf_k": 10})
    assert first != _cache_key(**{**base, "reranker_enabled": False})
    assert first != _cache_key(**{**base, "chunking_strategy": "ast"})
    assert first == _cache_key(**{**base, "query": "  FIND   parser "})


def test_ast_and_line_indexes_have_distinct_signatures(tmp_path: Path) -> None:
    from src.rag.repository_index import repository_index_signature

    settings = _settings(tmp_path)
    assert repository_index_signature(settings) == repository_index_signature(
        settings, "line"
    )
    assert repository_index_signature(settings, "ast") != repository_index_signature(
        settings, "line"
    )


def test_rag_eligibility_excludes_costly_generated_content() -> None:
    assert _rag_exclusion_reason("uv.lock", "unknown") == "lockfile"
    assert (
        _rag_exclusion_reason("web/app.min.js", "javascript") == "generated-or-snapshot"
    )
    assert _rag_exclusion_reason("src/app.py", "python") is None
    assert _rag_exclusion_reason("README.md", "markdown") is None


def test_existing_collection_dimension_mismatch_fails_with_migration_message(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    db = MagicMock()
    llm = MagicMock()
    with patch("src.rag.repository_index.QdrantClient") as client_class:
        client = client_class.return_value
        client.get_collections.return_value = SimpleNamespace(
            collections=[SimpleNamespace(name=settings.qdrant_collection)]
        )
        client.get_collection.return_value = SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors=SimpleNamespace(size=384, distance="Cosine")
                )
            )
        )
        with pytest.raises(RuntimeError, match="migrate to a versioned collection"):
            RepositoryIndexingPipeline(settings, llm, db)


@pytest.mark.asyncio
async def test_partial_upsert_failure_never_publishes(tmp_path: Path) -> None:
    pipeline, client, _llm, db = _pipeline(tmp_path)
    root = tmp_path / "repo"
    root.mkdir()
    content = "def main():\n    return 1\n"
    (root / "main.py").write_text(content)
    import hashlib

    manifest = _map(
        [
            {
                "path": "main.py",
                "content_hash": hashlib.sha256(content.encode()).hexdigest(),
                "size_bytes": len(content),
                "language": "python",
            }
        ]
    )
    pipeline.explorer.explore = MagicMock(return_value=RepositoryMap(**manifest))
    client.upsert.side_effect = RuntimeError("qdrant unavailable")

    with pytest.raises(RuntimeError, match="qdrant unavailable"):
        await pipeline.index_repository(
            root, manifest["repository_id"], manifest["revision"]
        )

    db.publish_repository_index.assert_not_awaited()


@pytest.mark.asyncio
async def test_retrieval_rejects_contaminated_results(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    llm = MagicMock()
    llm.embed = AsyncMock(return_value=[[0.1] * 768])
    db = MagicMock()
    db.get_ready_repository_index = AsyncMock(return_value={"generation": "gen-a"})
    with patch("src.rag.retriever.QdrantClient") as client_class:
        client_class.return_value.query_points.return_value = SimpleNamespace(
            points=[
                SimpleNamespace(
                    payload={
                        "repository_id": "repo-b",
                        "revision": "b" * 40,
                        "index_generation": "gen-b",
                        "text": "foreign",
                    },
                    score=1.0,
                )
            ]
        )
        retriever = RAGRetriever(settings, llm, db)
    retriever._redis = MagicMock(get=AsyncMock(return_value=None), setex=AsyncMock())

    result = await retriever.retrieve(
        "query", repository_id="repo-a", revision="a" * 40
    )
    assert result.chunks == []


def test_rrf_and_code_reranker_are_deterministic_with_stable_ties() -> None:
    def point(point_id: str, path: str, symbol: str, score: float):
        return SimpleNamespace(
            id=point_id,
            score=score,
            payload={
                "file_path": path,
                "symbol": symbol,
                "text": f"def {symbol}(): pass",
                "start_line": 1,
                "end_line": 1,
                "chunk_strategy": "tree-sitter",
            },
        )

    dense = [
        point("a", "src/other.py", "other", 0.9),
        point("b", "src/parser.py", "parse_config", 0.8),
    ]
    sparse = [
        point("b", "src/parser.py", "parse_config", 4.0),
        point("a", "src/other.py", "other", 3.0),
    ]
    first = _rerank(
        "parse config", _rrf_candidates(dense, sparse, 60), diversity_per_file=3
    )
    second = _rerank(
        "parse config", _rrf_candidates(dense, sparse, 60), diversity_per_file=3
    )
    assert (
        [item.point_id for item in first]
        == [item.point_id for item in second]
        == ["b", "a"]
    )
    assert first[0].dense_rank == 2 and first[0].sparse_rank == 1
    assert first[0].features["symbol_overlap"] > 0


@pytest.mark.asyncio
async def test_hybrid_degrades_to_scoped_sparse_when_dense_branch_fails(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    llm = MagicMock(embed=AsyncMock(side_effect=RuntimeError("ollama down")))
    db = MagicMock()
    db.get_ready_repository_index = AsyncMock(return_value={"generation": "gen-1"})
    sparse_hit = SimpleNamespace(
        id="s1",
        score=2.0,
        payload={
            "repository_id": "repo-a",
            "revision": "a" * 40,
            "index_generation": "gen-1",
            "file_path": "src/parser.py",
            "text": "def parse_config(): pass",
            "start_line": 1,
            "end_line": 1,
            "symbol": "parse_config",
            "chunk_strategy": "tree-sitter",
        },
    )
    with patch("src.rag.retriever.QdrantClient") as client_class:
        client_class.return_value.query_points.return_value = SimpleNamespace(
            points=[sparse_hit]
        )
        retriever = RAGRetriever(settings, llm, db)
    retriever._redis = MagicMock(get=AsyncMock(return_value=None), setex=AsyncMock())
    result = await retriever.retrieve(
        "parse config", repository_id="repo-a", revision="a" * 40
    )
    assert result.sources == ["src/parser.py"]
    assert result.diagnostics and result.diagnostics.errors == ["dense:RuntimeError"]
