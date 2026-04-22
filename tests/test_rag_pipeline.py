"""Tests for RAG ingestion pipeline and retriever."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.rag.ingestion import CodeIngestionPipeline, _sha256, _stable_id, EXTENSION_MAP


# ── Utility function tests ─────────────────────────────────────────────────────

class TestUtilityFunctions:
    def test_sha256_consistent(self) -> None:
        content = "print('hello')"
        assert _sha256(content) == _sha256(content)

    def test_sha256_different_content(self) -> None:
        assert _sha256("a") != _sha256("b")

    def test_stable_id_is_positive_int(self) -> None:
        id_ = _stable_id("src/main.py", 0)
        assert isinstance(id_, int)
        assert id_ >= 0

    def test_stable_id_is_stable(self) -> None:
        assert _stable_id("a.py", 1) == _stable_id("a.py", 1)

    def test_stable_id_differs_by_chunk(self) -> None:
        assert _stable_id("a.py", 0) != _stable_id("a.py", 1)

    def test_extension_map_coverage(self) -> None:
        for ext in [".py", ".js", ".ts", ".go", ".rs", ".java"]:
            assert ext in EXTENSION_MAP


# ── CodeIngestionPipeline unit tests ─────────────────────────────────────────

def _make_db(stored_hash: str | None = None) -> MagicMock:
    db = MagicMock()
    db.get_file_hash = AsyncMock(return_value=stored_hash)
    db.save_file_hash = AsyncMock()
    return db


def _make_llm() -> MagicMock:
    llm = MagicMock()
    llm.embed = AsyncMock(return_value=[[0.1] * 768])
    return llm


def _make_settings(tmp_path: Path | None = None) -> MagicMock:
    settings = MagicMock()
    settings.qdrant_url = "http://localhost:6333"
    settings.qdrant_collection = "codebase"
    return settings


class TestCodeIngestionPipelineChunking:
    """Test chunking logic without hitting Qdrant."""

    def _make_pipeline(self) -> CodeIngestionPipeline:
        settings = _make_settings()
        llm = _make_llm()
        db = _make_db()
        with patch("qdrant_client.QdrantClient") as MockQdrant:
            instance = MockQdrant.return_value
            instance.get_collections.return_value = MagicMock(collections=[])
            instance.create_collection = MagicMock()
            pipeline = CodeIngestionPipeline(settings, llm, db)
            pipeline.client = instance
        return pipeline

    def test_detect_language_python(self) -> None:
        pipeline = self._make_pipeline()
        assert pipeline._detect_language("foo.py") == "python"

    def test_detect_language_unknown(self) -> None:
        pipeline = self._make_pipeline()
        assert pipeline._detect_language("foo.xyz") == "unknown"

    def test_chunk_small_file(self) -> None:
        pipeline = self._make_pipeline()
        code = "def hello():\n    return 'world'\n"
        chunks = pipeline._chunk_code(code, "test.py")
        assert len(chunks) >= 1
        assert "hello" in chunks[0]["content"]

    def test_chunk_empty_file(self) -> None:
        pipeline = self._make_pipeline()
        chunks = pipeline._chunk_code("", "empty.py")
        assert chunks == []

    def test_chunk_metadata_contains_required_fields(self) -> None:
        pipeline = self._make_pipeline()
        code = "\n".join(f"x_{i} = {i}" for i in range(10))
        chunks = pipeline._chunk_code(code, "vars.py")
        for chunk in chunks:
            meta = chunk["metadata"]
            assert "file_path" in meta
            assert "language" in meta
            assert "start_line" in meta
            assert "end_line" in meta
            assert "chunk_type" in meta

    def test_chunk_large_file_uses_line_splitting(self) -> None:
        pipeline = self._make_pipeline()
        # 200 lines of code with no function/class boundaries
        code = "\n".join(f"var_{i} = {i}" for i in range(200))
        chunks = pipeline._chunk_code(code, "data.py", chunk_size=60, overlap=10)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk["content"].splitlines()) <= 60


class TestCodeIngestionPipelineDedup:
    @pytest.mark.asyncio
    async def test_skips_unchanged_files(self) -> None:
        """ingest_directory skips files whose hash matches the stored hash."""
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "main.py"
            src.write_text("print('hello')")
            content_hash = _sha256("print('hello')")

            settings = _make_settings()
            llm = _make_llm()
            db = _make_db(stored_hash=content_hash)  # hash matches → skip

            with patch("qdrant_client.QdrantClient") as MockQdrant:
                instance = MockQdrant.return_value
                instance.get_collections.return_value = MagicMock(collections=[])
                instance.create_collection = MagicMock()
                pipeline = CodeIngestionPipeline(settings, llm, db)
                pipeline.client = instance

            stats = await pipeline.ingest_directory(tmpdir, [".py"])
            assert stats["skipped"] == 1
            assert stats["processed"] == 0

    @pytest.mark.asyncio
    async def test_processes_new_files(self) -> None:
        """ingest_directory processes files not yet in the hash store."""
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "main.py"
            src.write_text("def foo():\n    pass\n")

            settings = _make_settings()
            llm = _make_llm()
            db = _make_db(stored_hash=None)  # no stored hash → process

            with patch("qdrant_client.QdrantClient") as MockQdrant:
                instance = MockQdrant.return_value
                instance.get_collections.return_value = MagicMock(collections=[])
                instance.create_collection = MagicMock()
                instance.upsert = MagicMock()
                instance.delete = MagicMock()
                instance.search = MagicMock(return_value=[])

                pipeline = CodeIngestionPipeline(settings, llm, db)
                pipeline.client = instance

            stats = await pipeline.ingest_directory(tmpdir, [".py"])
            assert stats["processed"] == 1
            db.save_file_hash.assert_awaited_once()
