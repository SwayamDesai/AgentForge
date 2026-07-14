"""Reproducible repository-scoped retrieval evaluation and strategy comparison."""

from __future__ import annotations

import asyncio
import json
import platform
import random
import statistics
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator

from src.rag.chunking import CHUNKER_VERSION
from src.rag.lexical import LEXICAL_TOKENIZER_VERSION
from src.rag.repository_index import INDEX_SCHEMA_VERSION
from src.rag.repository_index import repository_index_signature
from src.rag.retriever import RERANKER_VERSION, RETRIEVAL_VERSION, RAGRetriever


class GoldTarget(BaseModel):
    path: str = Field(min_length=1)
    symbol: str | None = None
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_evidence(self) -> "GoldTarget":
        if self.symbol is None and self.start_line is None:
            raise ValueError("Gold target requires a symbol or line interval")
        if (self.start_line is None) != (self.end_line is None):
            raise ValueError("Gold line evidence requires both start_line and end_line")
        if self.start_line and self.end_line and self.end_line < self.start_line:
            raise ValueError("Gold line interval is reversed")
        return self


class RetrievalQuestion(BaseModel):
    question_id: str = Field(min_length=1)
    query: str = Field(min_length=3)
    relevant: list[GoldTarget] = Field(min_length=1)


class RAGEvaluationDataset(BaseModel):
    dataset_id: str = Field(min_length=1)
    repository_id: str = Field(min_length=1)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    description: str
    questions: list[RetrievalQuestion] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_questions(self) -> "RAGEvaluationDataset":
        ids = [question.question_id for question in self.questions]
        if len(ids) != len(set(ids)):
            raise ValueError("question_id values must be unique")
        return self


def load_dataset(path: Path) -> RAGEvaluationDataset:
    return RAGEvaluationDataset.model_validate_json(path.read_text(encoding="utf-8"))


def _target_retrieved(target: GoldTarget, hit: Any) -> bool:
    if hit.file_path != target.path:
        return False
    if target.start_line is not None and target.end_line is not None:
        overlaps = (
            hit.start_line <= target.end_line and hit.end_line >= target.start_line
        )
        if not overlaps:
            return False
        return (
            target.symbol is None or hit.symbol is None or hit.symbol == target.symbol
        )
    return target.symbol is not None and hit.symbol == target.symbol


def score_questions(
    dataset: RAGEvaluationDataset,
    results: list[dict[str, Any]],
    *,
    k: int,
    strict_results: bool = False,
) -> dict[str, Any]:
    """Score every dataset question; missing/error results remain in the denominator."""
    result_ids = [str(result.get("question_id", "")) for result in results]
    expected_ids = {question.question_id for question in dataset.questions}
    if strict_results:
        duplicates = sorted({item for item in result_ids if result_ids.count(item) > 1})
        missing = sorted(expected_ids - set(result_ids))
        extra = sorted(set(result_ids) - expected_ids)
        if duplicates or missing or extra:
            raise ValueError(
                "Result cardinality mismatch: "
                f"duplicates={duplicates}, missing={missing}, extra={extra}"
            )
    by_id = {result["question_id"]: result for result in results}
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    latencies: list[float] = []
    foreign_hits = 0
    total_hits = 0
    empty = 0
    errors = 0
    per_question: list[dict[str, Any]] = []
    for question in dataset.questions:
        result = by_id.get(question.question_id, {})
        hits = result.get("hits", [])[:k]
        scoped_hits = [
            hit
            for hit in hits
            if hit.get("repository_id") == dataset.repository_id
            and hit.get("revision") == dataset.revision
        ]
        if not hits:
            empty += 1
        if result.get("errors"):
            errors += 1
        latencies.append(float(result.get("latency_ms", 0.0)))
        matched = {
            index
            for index, target in enumerate(question.relevant)
            if any(_target_retrieved(target, _Object(hit)) for hit in scoped_hits)
        }
        target_recall = len(matched) / len(question.relevant)
        recalls.append(target_recall)
        first_rank = next(
            (
                rank
                for rank, hit in enumerate(hits, start=1)
                if hit in scoped_hits
                and any(
                    _target_retrieved(target, _Object(hit))
                    for target in question.relevant
                )
            ),
            None,
        )
        reciprocal_ranks.append(1.0 / first_rank if first_rank else 0.0)
        total_hits += len(hits)
        question_foreign_hits = sum(
            1
            for hit in hits
            if hit.get("repository_id") != dataset.repository_id
            or hit.get("revision") != dataset.revision
        )
        foreign_hits += question_foreign_hits
        per_question.append(
            {
                "question_id": question.question_id,
                "target_recall": target_recall,
                "hit": 1.0 if matched else 0.0,
                "reciprocal_rank": reciprocal_ranks[-1],
                "latency_ms": latencies[-1],
                "contamination_rate": question_foreign_hits / len(hits)
                if hits
                else 0.0,
                "empty": not bool(hits),
                "error": bool(result.get("errors")),
            }
        )
    recall = statistics.fmean(recalls)
    hits = [item["hit"] for item in per_question]
    mrr = statistics.fmean(reciprocal_ranks)
    return {
        f"recall_at_{k}": recall,
        f"target_recall_at_{k}": recall,
        f"hit_at_{k}": statistics.fmean(hits),
        "mrr": mrr,
        "contamination_rate": foreign_hits / total_hits if total_hits else 0.0,
        "empty_rate": empty / len(dataset.questions),
        "error_rate": errors / len(dataset.questions),
        "latency_ms": {
            "p50": _percentile(latencies, 0.50),
            "p95": _percentile(latencies, 0.95),
        },
        "questions": len(dataset.questions),
        "hits_evaluated": total_hits,
        "confidence_intervals_95": {
            f"target_recall_at_{k}": _bootstrap_mean_ci(recalls),
            f"hit_at_{k}": _bootstrap_mean_ci(hits),
            "mrr": _bootstrap_mean_ci(reciprocal_ranks),
        },
        "per_question": per_question,
    }


async def evaluate_strategies(
    retriever: RAGRetriever,
    dataset: RAGEvaluationDataset,
    *,
    strategies: tuple[str, ...] = ("dense", "hybrid", "hybrid_rerank"),
    chunking_strategies: tuple[str, ...] = ("line", "ast"),
    k: int = 5,
    candidate_count: int = 30,
    warmup: bool = False,
) -> dict[str, Any]:
    """Run the complete pinned question set under identical retrieval budgets."""
    indexes: dict[str, dict[str, str]] = {}
    for chunking_strategy in chunking_strategies:
        signature = repository_index_signature(
            retriever.settings,
            chunking_strategy,  # type: ignore[arg-type]
        )
        ready = (
            await retriever.db.get_ready_repository_index(
                dataset.repository_id, dataset.revision, signature
            )
            if retriever.db is not None
            else None
        )
        if ready is None:
            raise ValueError(
                f"Evaluation snapshot is not READY for {chunking_strategy} chunking"
            )
        indexes[chunking_strategy] = {
            "signature": signature,
            "generation": ready["generation"],
        }
    try:
        qdrant_server = (await asyncio.to_thread(retriever.client.info)).version
    except Exception:
        qdrant_server = "unknown"
    strategy_reports: dict[str, Any] = {}
    for chunking_strategy in chunking_strategies:
        for strategy in strategies:
            if warmup:
                await retriever.retrieve(
                    dataset.questions[0].query,
                    n_results=k,
                    repository_id=dataset.repository_id,
                    revision=dataset.revision,
                    strategy=strategy,  # type: ignore[arg-type]
                    chunking_strategy=chunking_strategy,  # type: ignore[arg-type]
                    candidate_count=candidate_count,
                    use_cache=False,
                )
            raw: list[dict[str, Any]] = []
            for question in dataset.questions:
                context = await retriever.retrieve(
                    question.query,
                    n_results=k,
                    repository_id=dataset.repository_id,
                    revision=dataset.revision,
                    strategy=strategy,  # type: ignore[arg-type]
                    chunking_strategy=chunking_strategy,  # type: ignore[arg-type]
                    candidate_count=candidate_count,
                    use_cache=False,
                )
                raw.append(
                    {
                        "question_id": question.question_id,
                        "query": question.query,
                        "latency_ms": context.diagnostics.total_latency_ms
                        if context.diagnostics
                        else 0.0,
                        "errors": context.diagnostics.errors
                        if context.diagnostics
                        else [],
                        "hits": [hit.model_dump(mode="json") for hit in context.hits],
                    }
                )
            key = f"{chunking_strategy}:{strategy}"
            strategy_reports[key] = {
                "chunking_strategy": chunking_strategy,
                "retrieval_strategy": strategy,
                "metrics": score_questions(dataset, raw, k=k, strict_results=True),
                "queries": raw,
            }
    return {
        "schema_version": "1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset.model_dump(mode="json", exclude={"questions"}),
        "configuration": {
            "k": k,
            "candidate_count": candidate_count,
            "warmup": warmup,
            "cache_mode": "disabled",
            "strategies": list(strategies),
            "chunking_strategies": list(chunking_strategies),
            "chunker_version": CHUNKER_VERSION,
            "index_schema_version": INDEX_SCHEMA_VERSION,
            "lexical_tokenizer_version": LEXICAL_TOKENIZER_VERSION,
            "retrieval_version": RETRIEVAL_VERSION,
            "reranker_version": RERANKER_VERSION,
            "python": platform.python_version(),
            "qdrant_client": version("qdrant-client"),
            "qdrant_server": qdrant_server,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "llm_provider": retriever.settings.llm_provider,
            "embedding_model": retriever.settings.ollama_embed_model,
            "embedding_dimension": retriever.settings.embedding_dimension,
            "sparse_model": retriever.settings.rag_sparse_model,
            "rrf_k": retriever.settings.rag_rrf_k,
            "reranker_enabled": retriever.settings.rag_reranker_enabled,
            "diversity_per_file": retriever.settings.rag_diversity_per_file,
            "indexes": indexes,
        },
        "strategies": strategy_reports,
    }


def write_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * quantile
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _bootstrap_mean_ci(
    values: list[float], *, samples: int = 2_000, seed: int = 17
) -> dict[str, float]:
    """Return a deterministic percentile bootstrap interval for a sample mean."""
    if not values:
        return {"low": 0.0, "high": 0.0}
    generator = random.Random(seed)
    means = sorted(
        statistics.fmean(generator.choice(values) for _ in values)
        for _ in range(samples)
    )
    return {
        "low": _percentile(means, 0.025),
        "high": _percentile(means, 0.975),
    }


class _Object:
    def __init__(self, values: dict[str, Any]) -> None:
        self.__dict__.update(values)
