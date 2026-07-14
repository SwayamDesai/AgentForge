"""Release-gate tests for the multi-repository retrieval benchmark."""

from __future__ import annotations

from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from src.rag.evaluation_suite import (
    RAGEvaluationSuite,
    SuiteIntegrityError,
    aggregate_suite_reports,
    load_suite,
    validate_suite,
)

ROOT = Path(__file__).parents[1]
SUITE_PATH = ROOT / "benchmarks" / "rag" / "suites" / "python_v1.json"


def test_committed_suite_has_balanced_immutable_design() -> None:
    suite = load_suite(SUITE_PATH)
    questions = [question for repo in suite.repositories for question in repo.questions]
    assert len(questions) == 52
    assert len(suite.repositories) == 4
    assert suite.scope_language == "Python"
    assert {repo.language for repo in suite.repositories} == {"Python"}
    assert {repo.split for repo in suite.repositories} == {"development", "held_out"}
    assert all(len(repo.questions) == 13 for repo in suite.repositories)
    assert all(len(repo.revision) == 40 for repo in suite.repositories)
    assert all(target.evidence_sha256 for q in questions for target in q.relevant)


def test_suite_integrity_matches_pinned_checkouts() -> None:
    suite = load_suite(SUITE_PATH)
    summary = validate_suite(suite, project_root=ROOT, require_accepted=False)
    assert summary["questions"] == 52
    assert summary["difficulty"] == {"easy": 12, "medium": 24, "hard": 16}
    assert summary["taxonomy"]["data_flow"] + summary["taxonomy"]["cross_file"] >= 13


def test_committed_suite_passes_the_accepted_review_gate() -> None:
    suite = load_suite(SUITE_PATH)
    summary = validate_suite(suite, project_root=ROOT, require_accepted=True)
    assert summary["review_gate"] == "accepted"


def test_evidence_tampering_is_detected() -> None:
    data = load_suite(SUITE_PATH).model_dump(mode="json")
    data["repositories"][0]["questions"][0]["relevant"][0]["evidence_sha256"] = "0" * 64
    suite = RAGEvaluationSuite.model_validate(data)
    with pytest.raises(SuiteIntegrityError, match="evidence hash mismatch"):
        validate_suite(suite, project_root=ROOT, require_accepted=False)


def test_checkout_directory_cannot_escape_project_workspace() -> None:
    data = load_suite(SUITE_PATH).model_dump(mode="json")
    data["repositories"][0]["checkout_directory"] = "../outside"
    with pytest.raises(ValidationError, match="checkout_directory"):
        RAGEvaluationSuite.model_validate(data)


def test_dirty_tracked_snapshot_is_rejected() -> None:
    suite = load_suite(SUITE_PATH)
    real_run = subprocess.run

    def run_with_dirty_status(arguments, *args, **kwargs):
        if arguments[:3] == ["git", "status", "--porcelain=v1"]:
            return SimpleNamespace(returncode=0, stdout=" M changed.py\n", stderr="")
        return real_run(arguments, *args, **kwargs)

    with patch(
        "src.rag.evaluation_suite.subprocess.run", side_effect=run_with_dirty_status
    ):
        with pytest.raises(SuiteIntegrityError, match="tracked working tree is dirty"):
            validate_suite(suite, project_root=ROOT, require_accepted=False)


def test_aggregate_is_repository_macro_and_stratified() -> None:
    suite = load_suite(SUITE_PATH)
    reports: dict[str, dict] = {}
    for repo_index, repository in enumerate(suite.repositories):
        strategies = {}
        for strategy, gain in (("line:dense", 0.0), ("line:hybrid", 0.1)):
            per_question = [
                {
                    "question_id": question.question_id,
                    "target_recall": min(1.0, 0.4 + repo_index * 0.1 + gain),
                    "hit": 1.0,
                    "reciprocal_rank": 0.5 + gain,
                    "latency_ms": 10.0 + repo_index,
                    "empty": False,
                    "error": False,
                }
                for question in repository.questions
            ]
            value = 0.4 + repo_index * 0.1 + gain
            strategies[strategy] = {
                "metrics": {
                    "target_recall_at_5": value,
                    "hit_at_5": 1.0,
                    "mrr": 0.5 + gain,
                    "contamination_rate": 0.0,
                    "empty_rate": 0.0,
                    "error_rate": 0.0,
                    "per_question": per_question,
                }
            }
        reports[repository.repository_id] = {"strategies": strategies}
    aggregate = aggregate_suite_reports(suite, reports)
    dense = aggregate["strategies"]["line:dense"]
    assert dense["repository_macro"]["target_recall_at_5"] == pytest.approx(0.55)
    assert set(dense["by_language"]) == {repo.language for repo in suite.repositories}
    assert set(dense["stratified"]) == {"taxonomy", "difficulty"}
    assert aggregate["paired_deltas"]["line:hybrid"]["deltas"]["mrr"][
        "mean"
    ] == pytest.approx(0.1)

    held_out_ids = {
        repo.repository_id for repo in suite.repositories if repo.split == "held_out"
    }
    held_out = aggregate_suite_reports(
        suite, {repo_id: reports[repo_id] for repo_id in held_out_ids}
    )
    held_out_dense = held_out["strategies"]["line:dense"]
    assert set(held_out_dense["by_repository"]) == held_out_ids
    assert held_out_dense["question_micro"]["questions"] == 26
    assert held_out["paired_deltas"]["line:hybrid"]["baseline"] == "line:dense"
