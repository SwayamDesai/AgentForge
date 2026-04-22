#!/usr/bin/env python3
"""CLI script to ingest a codebase directory into the RAG vector store.

Usage
-----
    uv run python scripts/ingest_codebase.py /path/to/project [--ext .py .ts]
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import click
import structlog

from src.core.config import Settings
from src.core.database import Database
from src.core.llm import LLMProvider
from src.rag.ingestion import CodeIngestionPipeline

structlog.configure(processors=[structlog.dev.ConsoleRenderer()])
logger = structlog.get_logger()


@click.command()
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
@click.option(
    "--ext",
    multiple=True,
    default=[".py", ".js", ".ts", ".jsx", ".tsx", ".go", ".rs", ".java"],
    show_default=True,
    help="File extensions to include (repeatable).",
)
def main(directory: str, ext: tuple[str, ...]) -> None:
    """Ingest DIRECTORY into the RAG vector store."""
    asyncio.run(_ingest(directory, list(ext)))


async def _ingest(directory: str, extensions: list[str]) -> None:
    settings = Settings()
    db = Database(settings)
    await db.init_db()

    llm = LLMProvider(settings)
    pipeline = CodeIngestionPipeline(settings, llm, db)

    logger.info("ingest_start", directory=directory, extensions=extensions)
    stats = await pipeline.ingest_directory(directory, extensions)
    logger.info("ingest_done", **stats)

    await db.close()


if __name__ == "__main__":
    main()
