"""Metric and dataset integrity tests for repository RAG evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from src.core.config import Settings
from src.core.models import RAGContext, RetrievalDiagnostics
from src.rag.evaluation import (
    RAGEvaluationDataset,
    evaluate_strategies,
    load_dataset,
    score_questions,
    write_report,
)


def _dataset() -> RAGEvaluationDataset:
    return RAGEvaluationDataset.model_validate(
        {
            "dataset_id": "fixture",
            "repository_id": "repo-a",
            "revision": "a" * 40,
            "description": "metric fixture",
            "questions": [
                {
                    "question_id": "q1",
                    "query": "find parser method",
                    "relevant": [
                        {"path": "src/a.py", "symbol": "parse"},
                        {"path": "src/b.py", "start_line": 10, "end_line": 12},
                    ],
                },
                {
                    "question_id": "q2",
                    "query": "find missing thing",
                    "relevant": [{"path": "src/missing.py", "symbol": "missing"}],
                },
            ],
        }
    )


def test_metric_math_keeps_empty_and_error_queries_in_denominator() -> None:
    results = [
        {
            "question_id": "q1",
            "latency_ms": 10,
            "errors": [],
            "hits": [
                {
                    "repository_id": "repo-a",
                    "revision": "a" * 40,
                    "file_path": "irrelevant.py",
                    "symbol": None,
                    "start_line": 1,
                    "end_line": 2,
                },
                {
                    "repository_id": "repo-a",
                    "revision": "a" * 40,
                    "file_path": "src/a.py",
                    "symbol": "parse",
                    "start_line": 2,
                    "end_line": 5,
                },
                {
                    "repository_id": "foreign",
                    "revision": "b" * 40,
                    "file_path": "src/b.py",
                    "symbol": None,
                    "start_line": 11,
                    "end_line": 11,
                },
            ],
        },
        {"question_id": "q2", "latency_ms": 30, "errors": ["dense:error"], "hits": []},
    ]
    metrics = score_questions(_dataset(), results, k=3)
    assert metrics["recall_at_3"] == 0.25
    assert metrics["target_recall_at_3"] == 0.25
    assert metrics["hit_at_3"] == 0.5
    assert metrics["mrr"] == 0.25
    assert metrics["contamination_rate"] == pytest.approx(1 / 3)
    assert metrics["empty_rate"] == 0.5
    assert metrics["error_rate"] == 0.5
    assert metrics["latency_ms"] == {"p50": 20.0, "p95": 29.0}


def test_strict_metric_scoring_rejects_missing_extra_and_duplicate_results() -> None:
    results = [
        {"question_id": "q1", "hits": []},
        {"question_id": "q1", "hits": []},
        {"question_id": "unknown", "hits": []},
    ]
    with pytest.raises(ValueError, match="Result cardinality mismatch"):
        score_questions(_dataset(), results, k=5, strict_results=True)


def test_gold_interval_prevents_same_name_symbol_false_positive() -> None:
    dataset = RAGEvaluationDataset.model_validate(
        {
            "dataset_id": "same-symbol",
            "repository_id": "repo-a",
            "revision": "a" * 40,
            "description": "duplicate symbol regression",
            "questions": [
                {
                    "question_id": "second-fill",
                    "query": "find the second fill implementation",
                    "relevant": [
                        {
                            "path": "src/buffer.rs",
                            "symbol": "fill",
                            "start_line": 100,
                            "end_line": 120,
                        }
                    ],
                }
            ],
        }
    )
    metrics = score_questions(
        dataset,
        [
            {
                "question_id": "second-fill",
                "hits": [
                    {
                        "repository_id": "repo-a",
                        "revision": "a" * 40,
                        "file_path": "src/buffer.rs",
                        "symbol": "fill",
                        "start_line": 20,
                        "end_line": 40,
                    }
                ],
            }
        ],
        k=5,
    )
    assert metrics["target_recall_at_5"] == 0.0


def test_malformed_dataset_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"dataset_id": "bad", "revision": "main"}))
    with pytest.raises(ValidationError):
        load_dataset(path)


def test_committed_agentforge_dataset_is_valid() -> None:
    path = Path(__file__).parents[1] / "benchmarks" / "rag" / "agentforge_v1.json"
    dataset = load_dataset(path)
    assert len(dataset.questions) >= 5
    assert len(dataset.revision) == 40


@pytest.mark.asyncio
async def test_strategy_report_records_reproducible_configuration(
    tmp_path: Path,
) -> None:
    dataset = _dataset()
    context = RAGContext(
        chunks=[],
        sources=[],
        scores=[],
        diagnostics=RetrievalDiagnostics(
            strategy="dense",
            candidate_count=0,
            returned_count=0,
            total_latency_ms=5,
        ),
    )
    settings = Settings(_env_file=None, memory_enabled=False)
    database = SimpleNamespace(
        get_ready_repository_index=AsyncMock(
            return_value={"generation": "generation-1"}
        )
    )
    retriever = SimpleNamespace(
        settings=settings,
        db=database,
        client=SimpleNamespace(info=lambda: SimpleNamespace(version="1.16.3")),
        retrieve=AsyncMock(return_value=context),
    )
    report = await evaluate_strategies(
        retriever, dataset, strategies=("dense",), k=3, candidate_count=10
    )
    config = report["configuration"]
    assert config["indexes"]["ast"]["generation"] == "generation-1"
    assert config["indexes"]["line"]["generation"] == "generation-1"
    assert config["qdrant_server"] == "1.16.3"
    assert config["embedding_model"] == settings.ollama_embed_model
    assert config["embedding_dimension"] == 768
    output = tmp_path / "report.json"
    write_report(report, output)
    assert json.loads(output.read_text()) == report
