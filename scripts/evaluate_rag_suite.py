#!/usr/bin/env python3
"""Run isolated retrieval experiments over a reviewed multi-repository suite."""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import click

from src.core.config import Settings
from src.core.database import Database
from src.core.llm import LLMProvider
from src.rag.evaluation import evaluate_strategies, write_report
from src.rag.evaluation_suite import (
    aggregate_suite_reports,
    load_suite,
    suite_sha256,
    validate_suite,
)
from src.rag.repository_index import RepositoryIndexingPipeline
from src.rag.retriever import RAGRetriever


@click.command()
@click.argument(
    "suite_path", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "--split",
    type=click.Choice(["development", "held_out", "all"]),
    default="development",
    show_default=True,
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
    suite_path: Path,
    split: str,
    output_dir: Path,
    k: int,
    candidates: int,
    warmup: bool,
) -> None:
    """Evaluate only independently accepted questions in SUITE_PATH."""
    asyncio.run(_run(suite_path.resolve(), split, output_dir, k, candidates, warmup))


async def _run(
    suite_path: Path,
    split: str,
    output_dir: Path,
    k: int,
    candidates: int,
    warmup: bool,
) -> None:
    root = Path(__file__).resolve().parents[1]
    suite = load_suite(suite_path)
    integrity = validate_suite(suite, project_root=root, require_accepted=True)
    selected = [
        repo for repo in suite.repositories if split == "all" or repo.split == split
    ]
    settings = Settings()
    database = Database(settings)
    reports: dict[str, dict] = {}
    try:
        await database.init_db()
        llm = LLMProvider(settings)
        retriever = RAGRetriever(settings, llm, database)
        for repository in selected:
            checkout = root / repository.checkout_directory
            for chunking_strategy in ("line", "ast"):
                await RepositoryIndexingPipeline(
                    settings,
                    llm,
                    database,
                    chunking_strategy=chunking_strategy,
                ).index_repository(
                    checkout, repository.repository_id, repository.revision
                )
            reports[repository.repository_id] = await evaluate_strategies(
                retriever,
                repository.as_evaluation_dataset(),
                k=k,
                candidate_count=candidates,
                warmup=warmup,
            )
        report = {
            "schema_version": "1",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "suite": {
                "suite_id": suite.suite_id,
                "suite_sha256": suite_sha256(suite_path),
                "path": suite_path.relative_to(root).as_posix(),
                "split": split,
                "integrity": integrity,
            },
            "repository_reports": reports,
        }
        report["aggregate"] = aggregate_suite_reports(suite, reports)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = output_dir / f"rag_{suite.suite_id}_{split}_{stamp}.json"
        write_report(report, output)
        click.echo(f"Wrote immutable raw and aggregate evaluation output to {output}")
    finally:
        await database.close()


if __name__ == "__main__":
    main()
