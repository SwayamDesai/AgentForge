"""Code-aware ingestion pipeline — chunks source files and stores them in Qdrant.

Patterns implemented
--------------------
Bloom-filter dedup  — file_hashes table in PostgreSQL; skip unchanged files
Write-ahead log     — hash saved only after successful upsert
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, TYPE_CHECKING

import structlog
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    PointStruct,
    VectorParams,
)

from src.core.config import Settings

if TYPE_CHECKING:
    from src.core.llm import LLMProvider
    from src.core.database import Database

logger = structlog.get_logger(__name__)

# Embedding dimension for nomic-embed-text
EMBED_DIM = 768

# File extensions → language names
EXTENSION_MAP: dict[str, str] = {
    ".py": "python", ".js": "javascript", ".ts": "typescript",
    ".jsx": "javascript", ".tsx": "typescript", ".java": "java",
    ".go": "go", ".rs": "rust", ".cpp": "cpp", ".c": "c",
    ".h": "c", ".hpp": "cpp", ".rb": "ruby", ".php": "php",
    ".swift": "swift", ".kt": "kotlin", ".cs": "csharp",
    ".scala": "scala", ".sh": "shell", ".bash": "shell",
    ".yaml": "yaml", ".yml": "yaml", ".json": "json",
    ".toml": "toml", ".sql": "sql", ".html": "html", ".css": "css",
}

DEFAULT_EXTENSIONS: list[str] = [
    ".py", ".js", ".ts", ".jsx", ".tsx",
    ".java", ".go", ".rs", ".cpp", ".c", ".rb", ".sh",
]

SKIP_DIRS: set[str] = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__",
    ".mypy_cache", ".pytest_cache", "venv", ".venv", "env",
    ".tox", ".nox", "dist", "build", ".next", ".nuxt",
    "target", "data",
}

BOUNDARY_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "python": [re.compile(r"^(class\s+\w+|def\s+\w+|async\s+def\s+\w+)", re.MULTILINE)],
    "javascript": [re.compile(
        r"^(function\s+\w+|class\s+\w+|const\s+\w+\s*=\s*(async\s+)?\(|"
        r"export\s+(default\s+)?(function|class)\s+\w+)", re.MULTILINE)],
    "typescript": [re.compile(
        r"^(function\s+\w+|class\s+\w+|const\s+\w+\s*=\s*(async\s+)?\(|"
        r"export\s+(default\s+)?(function|class|interface|type)\s+\w+|"
        r"interface\s+\w+|type\s+\w+)", re.MULTILINE)],
    "go": [re.compile(r"^(func\s+(\(\w+\s+\*?\w+\)\s+)?\w+|type\s+\w+\s+(struct|interface))", re.MULTILINE)],
    "rust": [re.compile(r"^(pub\s+)?(fn\s+\w+|struct\s+\w+|enum\s+\w+|trait\s+\w+|impl\s+)", re.MULTILINE)],
    "ruby": [re.compile(r"^(class\s+\w+|module\s+\w+|def\s+\w+)", re.MULTILINE)],
}


class CodeIngestionPipeline:
    """Ingest source code files into Qdrant with code-aware chunking."""

    def __init__(self, settings: Settings, llm_provider: "LLMProvider", db: "Database") -> None:
        self.settings = settings
        self.llm = llm_provider
        self.db = db
        self.client = QdrantClient(url=settings.qdrant_url)
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """Create the codebase collection if it doesn't already exist."""
        collections = [c.name for c in self.client.get_collections().collections]
        if self.settings.qdrant_collection not in collections:
            self.client.create_collection(
                collection_name=self.settings.qdrant_collection,
                vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
            )
            logger.info("qdrant_collection_created", name=self.settings.qdrant_collection)
        else:
            logger.debug("qdrant_collection_exists", name=self.settings.qdrant_collection)

    # ── Public API ────────────────────────────────────────────────────────────

    async def ingest_directory(
        self,
        directory: str,
        extensions: list[str] | None = None,
    ) -> dict[str, int]:
        """Recursively ingest all code files from a directory.

        Returns counts: processed, skipped (unchanged), failed.
        """
        if extensions is None:
            extensions = DEFAULT_EXTENSIONS
        ext_set = set(extensions)
        root = Path(directory).resolve()
        stats = {"processed": 0, "skipped": 0, "failed": 0}

        if not root.is_dir():
            raise FileNotFoundError(f"Directory not found: {root}")

        for path in sorted(root.rglob("*")):
            if path.is_dir():
                continue
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if path.suffix not in ext_set:
                continue

            try:
                content = path.read_text(encoding="utf-8", errors="replace")
            except (OSError, PermissionError) as exc:
                logger.warning("file_read_error", path=str(path), error=str(exc))
                stats["failed"] += 1
                continue

            file_hash = _sha256(content)
            relative_path = str(path.relative_to(root))

            # BLOOM FILTER: skip unchanged files
            stored_hash = await self.db.get_file_hash(relative_path)
            if stored_hash == file_hash:
                logger.debug("file_unchanged", path=relative_path)
                stats["skipped"] += 1
                continue

            try:
                await self._ingest_file_content(relative_path, content, file_hash)
                # Write-ahead log: update hash only after successful upsert
                await self.db.save_file_hash(relative_path, file_hash)
                stats["processed"] += 1
                logger.info("file_ingested", path=relative_path)
            except Exception as exc:
                logger.error("ingest_error", path=relative_path, error=str(exc))
                stats["failed"] += 1

        logger.info("directory_ingestion_complete", directory=str(root), **stats)
        return stats

    async def ingest_file(self, file_path: str) -> None:
        """Ingest a single file into Qdrant."""
        path = Path(file_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        content = path.read_text(encoding="utf-8", errors="replace")
        file_hash = _sha256(content)
        await self._ingest_file_content(str(path), content, file_hash)
        await self.db.save_file_hash(str(path), file_hash)
        logger.info("single_file_ingested", path=str(path))

    # ── Internal helpers ──────────────────────────────────────────────────────

    async def _ingest_file_content(self, file_path: str, content: str, file_hash: str) -> None:
        """Chunk → embed → upsert into Qdrant (replaces old chunks for this file)."""
        # Delete stale points for this file before upserting new ones
        self._delete_file_points(file_path)

        chunks = self._chunk_code(content, file_path)
        if not chunks:
            return

        texts = [c["content"] for c in chunks]
        embeddings = await self.llm.embed(texts)

        points: list[PointStruct] = []
        for idx, (chunk, vector) in enumerate(zip(chunks, embeddings)):
            point_id = _stable_id(file_path, idx)
            payload = {**chunk["metadata"], "text": chunk["content"], "file_hash": file_hash}
            points.append(PointStruct(id=point_id, vector=vector, payload=payload))

        self.client.upsert(collection_name=self.settings.qdrant_collection, points=points)

    def _delete_file_points(self, file_path: str) -> None:
        """Remove all Qdrant points whose payload file_path matches."""
        from qdrant_client.http.models import Filter, FieldCondition, MatchValue, FilterSelector
        try:
            self.client.delete(
                collection_name=self.settings.qdrant_collection,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[FieldCondition(key="file_path", match=MatchValue(value=file_path))]
                    )
                ),
            )
        except Exception:
            pass  # Collection may be empty — not an error

    def _chunk_code(
        self,
        code: str,
        file_path: str,
        chunk_size: int = 60,
        overlap: int = 10,
    ) -> list[dict[str, Any]]:
        """Code-aware chunking respecting function/class boundaries."""
        language = self._detect_language(file_path)
        lines = code.splitlines(keepends=True)
        if not lines:
            return []

        boundary_indices = self._find_boundaries(code, language)
        segments: list[tuple[int, int]] = []
        if boundary_indices:
            for i, start in enumerate(boundary_indices):
                end = boundary_indices[i + 1] if i + 1 < len(boundary_indices) else len(lines)
                segments.append((start, end))
            if boundary_indices[0] > 0:
                segments.insert(0, (0, boundary_indices[0]))
        else:
            segments.append((0, len(lines)))

        chunks: list[dict[str, Any]] = []
        for seg_start, seg_end in segments:
            seg_lines = lines[seg_start:seg_end]
            seg_len = len(seg_lines)
            if seg_len <= chunk_size:
                text = "".join(seg_lines).rstrip("\n")
                if text.strip():
                    chunks.append({"content": text, "metadata": {
                        "file_path": file_path, "start_line": seg_start + 1,
                        "end_line": seg_end, "language": language, "chunk_type": "semantic",
                    }})
            else:
                pos = 0
                while pos < seg_len:
                    end_pos = min(pos + chunk_size, seg_len)
                    text = "".join(seg_lines[pos:end_pos]).rstrip("\n")
                    if text.strip():
                        chunks.append({"content": text, "metadata": {
                            "file_path": file_path, "start_line": seg_start + pos + 1,
                            "end_line": seg_start + end_pos, "language": language,
                            "chunk_type": "lines",
                        }})
                    if end_pos >= seg_len:
                        break
                    pos += chunk_size - overlap
        return chunks

    def _find_boundaries(self, code: str, language: str) -> list[int]:
        patterns = BOUNDARY_PATTERNS.get(language, [
            re.compile(r"^(def\s+\w+|class\s+\w+|function\s+\w+|func\s+\w+)", re.MULTILINE)
        ])
        positions: set[int] = set()
        for pattern in patterns:
            for match in pattern.finditer(code):
                positions.add(code[: match.start()].count("\n"))
        return sorted(positions)

    @staticmethod
    def _detect_language(file_path: str) -> str:
        return EXTENSION_MAP.get(Path(file_path).suffix.lower(), "unknown")


# ── Utility functions ─────────────────────────────────────────────────────────

def _sha256(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()


def _stable_id(file_path: str, chunk_idx: int) -> int:
    """Produce a stable 64-bit int ID for a Qdrant point."""
    raw = f"{file_path}::{chunk_idx}".encode()
    digest = hashlib.md5(raw).hexdigest()
    return int(digest[:16], 16) & 0x7FFFFFFFFFFFFFFF  # positive int64
