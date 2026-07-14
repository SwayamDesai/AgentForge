#!/usr/bin/env python3
"""Index one configured repository at its exact current Git commit.

Use ``GET /repositories`` or the interactive CLI to find the opaque repository
ID. Repository roots are controlled by ``REPOSITORY_ROOTS``; arbitrary paths
are intentionally not accepted.

Usage
-----
    uv run python scripts/ingest_codebase.py REPOSITORY_ID
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).parent.parent))

import click
import structlog

from src.core.config import Settings
from src.core.database import Database
from src.core.llm import LLMProvider
from src.rag.repository_index import RepositoryIndexingPipeline
from src.repository.service import RepositoryService

structlog.configure(processors=[structlog.dev.ConsoleRenderer()])
logger = structlog.get_logger()


@click.command()
@click.argument("repository_id")
def main(repository_id: str) -> None:
    """Index configured REPOSITORY_ID into the scoped RAG store."""
    asyncio.run(_index(repository_id))


async def _index(repository_id: str) -> None:
    settings = Settings()
    database = Database(settings)
    repositories = RepositoryService(settings)
    worktree = None
    try:
        await database.init_db()
        repository = await repositories.get(repository_id)
        worktree = await repositories.create_worktree(
            repository.repository_id,
            uuid4(),
            repository.head_commit,
        )
        pipeline = RepositoryIndexingPipeline(
            settings,
            LLMProvider(settings),
            database,
        )
        logger.info(
            "repository_index_start",
            repository_id=repository.repository_id,
            revision=repository.head_commit,
        )
        result = await pipeline.index_repository(
            worktree.path,
            repository.repository_id,
            repository.head_commit,
        )
        logger.info(
            "repository_index_done",
            repository_id=repository.repository_id,
            revision=repository.head_commit,
            generation=result["generation"],
            cache_hit=result["cache_hit"],
            stats=result.get("stats", {}),
        )
    finally:
        try:
            if worktree is not None:
                await repositories.remove_worktree(worktree)
        finally:
            await database.close()


if __name__ == "__main__":
    main()
