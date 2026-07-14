#!/usr/bin/env python3
"""Index and compare retrieval strategies on a pinned repository question set."""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).parent.parent))

import click

from src.core.config import Settings
from src.core.database import Database
from src.core.llm import LLMProvider
from src.rag.evaluation import evaluate_strategies, load_dataset, write_report
from src.rag.repository_index import RepositoryIndexingPipeline
from src.rag.retriever import RAGRetriever
from src.repository.service import RepositoryConflictError, RepositoryService


@click.command()
@click.argument("dataset", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--configured-repository-id", required=True, help="ID from GET /repositories"
)
@click.option(
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("benchmarks/results"),
    show_default=True,
)
@click.option("--k", default=5, type=click.IntRange(1, 20), show_default=True)
@click.option(
    "--candidates", default=30, type=click.IntRange(5, 200), show_default=True
)
@click.option("--warmup/--no-warmup", default=True, show_default=True)
def main(
    dataset: Path,
    configured_repository_id: str,
    output_dir: Path,
    k: int,
    candidates: int,
    warmup: bool,
) -> None:
    """Evaluate dense, hybrid, and reranked retrieval on DATASET."""
    asyncio.run(
        _run(dataset, configured_repository_id, output_dir, k, candidates, warmup)
    )


async def _run(
    dataset_path: Path,
    configured_repository_id: str,
    output_dir: Path,
    k: int,
    candidates: int,
    warmup: bool,
) -> None:
    dataset = load_dataset(dataset_path)
    settings = Settings()
    database = Database(settings)
    repositories = RepositoryService(settings)
    worktree = None
    try:
        await database.init_db()
        repository = await repositories.get(configured_repository_id)
        if repository.head_commit != dataset.revision:
            raise RepositoryConflictError(
                "Evaluation dataset revision does not equal the configured repository HEAD"
            )
        worktree = await repositories.create_worktree(
            repository.repository_id, uuid4(), dataset.revision
        )
        llm = LLMProvider(settings)
        for chunking_strategy in ("line", "ast"):
            await RepositoryIndexingPipeline(
                settings,
                llm,
                database,
                chunking_strategy=chunking_strategy,
            ).index_repository(worktree.path, dataset.repository_id, dataset.revision)
        report = await evaluate_strategies(
            RAGRetriever(settings, llm, database),
            dataset,
            k=k,
            candidate_count=candidates,
            warmup=warmup,
        )
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = output_dir / f"rag_{dataset.dataset_id}_{stamp}.json"
        write_report(report, output)
        click.echo(f"Wrote reproducible RAG evaluation report to {output}")
    finally:
        try:
            if worktree is not None:
                await repositories.remove_worktree(worktree)
        finally:
            await database.close()


if __name__ == "__main__":
    main()
