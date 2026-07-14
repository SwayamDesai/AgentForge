#!/usr/bin/env python3
"""Create Qdrant collections (idempotent — safe to run multiple times).

Collections
-----------
codebase_v3   — named dense + BM25/IDF repository retrieval index
embedding cache — content-addressed dense embeddings
agent_memory  — semantic memory for distilled learnings
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import structlog
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

from src.core.config import Settings
from src.rag.repository_index import RepositoryIndexingPipeline

structlog.configure(processors=[structlog.dev.ConsoleRenderer()])
logger = structlog.get_logger()


def main() -> None:
    settings = Settings()
    logger.info("setup_qdrant_start", url=settings.qdrant_url)

    client = QdrantClient(url=settings.qdrant_url)
    # The indexing pipeline owns and validates the versioned dense+sparse schema.
    RepositoryIndexingPipeline.initialize_schema(settings)
    existing = {c.name for c in client.get_collections().collections}
    name = "agent_memory"
    if name in existing:
        logger.info("collection_exists", name=name)
    else:
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(
                size=settings.embedding_dimension, distance=Distance.COSINE
            ),
        )
        logger.info("collection_created", name=name, dim=settings.embedding_dimension)

    logger.info("setup_qdrant_complete")


if __name__ == "__main__":
    main()
