#!/usr/bin/env python3
"""Create Qdrant collections (idempotent — safe to run multiple times).

Collections
-----------
codebase      — indexed source code for RAG (nomic-embed-text, dim=768)
agent_memory  — semantic memory for distilled learnings (dim=768)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import structlog
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

from src.core.config import Settings

structlog.configure(processors=[structlog.dev.ConsoleRenderer()])
logger = structlog.get_logger()

_EMBED_DIM = 768
_COLLECTIONS = ["codebase", "agent_memory"]


def main() -> None:
    settings = Settings()
    logger.info("setup_qdrant_start", url=settings.qdrant_url)

    client = QdrantClient(url=settings.qdrant_url)
    existing = {c.name for c in client.get_collections().collections}

    for name in _COLLECTIONS:
        if name in existing:
            logger.info("collection_exists", name=name)
        else:
            client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=_EMBED_DIM, distance=Distance.COSINE),
            )
            logger.info("collection_created", name=name, dim=_EMBED_DIM)

    logger.info("setup_qdrant_complete")


if __name__ == "__main__":
    main()
