"""Integrity and aggregate scoring for multi-repository RAG benchmarks."""

from __future__ import annotations

import hashlib
import re
import random
import statistics
import subprocess
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from src.rag.evaluation import GoldTarget, RAGEvaluationDataset, RetrievalQuestion

Taxonomy = Literal[
    "symbol_lookup",
    "behavior",
    "data_flow",
    "config_dependency",
    "test_linkage",
    "cross_file",
]
Difficulty = Literal["easy", "medium", "hard"]
Split = Literal["development", "held_out"]
ReviewStatus = Literal["pending", "accepted", "rejected"]


class EvidenceTarget(GoldTarget):
    """A gold interval tied to the exact bytes of an immutable snapshot."""

    qualified_symbol: str = Field(min_length=1)
    file_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def require_interval(self) -> "EvidenceTarget":
        if self.start_line is None or self.end_line is None:
            raise ValueError("Suite gold targets require an exact line interval")
        return self


class ReviewRecord(BaseModel):
    status: ReviewStatus
    reviewer: str = Field(min_length=1)
    reviewed_at: str = Field(min_length=1)
    notes: str = Field(min_length=3)

    @model_validator(mode="after")
    def accepted_review_has_provenance(self) -> "ReviewRecord":
        if self.status == "accepted":
            if self.reviewer in {"unassigned", "not-reviewed"}:
                raise ValueError("accepted review requires an independent reviewer")
            if not re.match(r"^\d{4}-\d{2}-\d{2}T", self.reviewed_at):
                raise ValueError("accepted review requires an ISO-8601 timestamp")
        return self


class SuiteQuestion(BaseModel):
    question_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]+$")
    query: str = Field(min_length=12)
    taxonomy: Taxonomy
    difficulty: Difficulty
    rationale: str = Field(min_length=12)
    author: str = Field(min_length=1)
    review: ReviewRecord
    relevant: list[EvidenceTarget] = Field(min_length=1)

    @model_validator(mode="after")
    def hard_questions_are_multihop(self) -> "SuiteQuestion":
        if self.difficulty == "hard" and len(self.relevant) < 2:
            raise ValueError("Hard questions require at least two gold targets")
        if self.taxonomy == "cross_file":
            if len({target.path for target in self.relevant}) < 2:
                raise ValueError("Cross-file questions require targets in two files")
        return self


class RepositoryDataset(BaseModel):
    dataset_id: str = Field(min_length=1)
    repository_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    language: str = Field(min_length=1)
    split: Split
    upstream_url: str = Field(pattern=r"^https://github\.com/.+\.git$")
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    tree_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    license_spdx: str = Field(min_length=1)
    license_path: str = Field(min_length=1)
    license_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkout_directory: str = Field(
        pattern=r"^workspace/rag-eval-repositories/[A-Za-z0-9._-]+$"
    )
    questions: list[SuiteQuestion] = Field(min_length=1)

    def as_evaluation_dataset(self) -> RAGEvaluationDataset:
        return RAGEvaluationDataset(
            dataset_id=self.dataset_id,
            repository_id=self.repository_id,
            revision=self.revision,
            description=f"{self.name} {self.language} retrieval benchmark",
            questions=[
                RetrievalQuestion(
                    question_id=question.question_id,
                    query=question.query,
                    relevant=[
                        GoldTarget.model_validate(t.model_dump())
                        for t in question.relevant
                    ],
                )
                for question in self.questions
            ],
        )


class RAGEvaluationSuite(BaseModel):
    schema_version: Literal["1"]
    suite_id: str = Field(min_length=1)
    scope_language: str = Field(min_length=1)
    description: str = Field(min_length=1)
    created_at: str = Field(min_length=1)
    author: str = Field(min_length=1)
    repositories: list[RepositoryDataset] = Field(min_length=4)

    @model_validator(mode="after")
    def unique_ids(self) -> "RAGEvaluationSuite":
        repo_ids = [repo.repository_id for repo in self.repositories]
        if len(repo_ids) != len(set(repo_ids)):
            raise ValueError("repository_id values must be unique")
        question_ids = [
            q.question_id for repo in self.repositories for q in repo.questions
        ]
        if len(question_ids) != len(set(question_ids)):
            raise ValueError("question_id values must be globally unique")
        return self


class SuiteIntegrityError(ValueError):
    """Raised when a suite cannot be reproduced from its pinned snapshots."""


def load_suite(path: Path) -> RAGEvaluationSuite:
    return RAGEvaluationSuite.model_validate_json(path.read_text(encoding="utf-8"))


def suite_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_suite(
    suite: RAGEvaluationSuite,
    *,
    project_root: Path,
    require_accepted: bool = True,
) -> dict[str, Any]:
    """Verify provenance, balance, review state and exact source evidence."""
    errors: list[str] = []
    all_questions = [q for repo in suite.repositories for q in repo.questions]
    if not 50 <= len(all_questions) <= 100:
        errors.append("suite must contain 50-100 questions")
    if {repo.language for repo in suite.repositories} != {suite.scope_language}:
        errors.append("every repository must match the suite language scope")
    if len(suite.repositories) < 4:
        errors.append("suite must contain at least four repositories")
    max_share = max(len(repo.questions) for repo in suite.repositories) / len(
        all_questions
    )
    if max_share > 0.30:
        errors.append("no repository may contribute more than 30% of questions")
    if not any(repo.split == "development" for repo in suite.repositories):
        errors.append("suite has no development split")
    if not any(repo.split == "held_out" for repo in suite.repositories):
        errors.append("suite has no repository-disjoint held-out split")

    taxonomy = Counter(q.taxonomy for q in all_questions)
    difficulty = Counter(q.difficulty for q in all_questions)
    if taxonomy["symbol_lookup"] / len(all_questions) > 0.25:
        errors.append("direct symbol lookups exceed 25%")
    if (taxonomy["cross_file"] + taxonomy["data_flow"]) / len(all_questions) < 0.25:
        errors.append("cross-file and data-flow coverage is below 25%")
    for category in ("behavior", "config_dependency", "test_linkage"):
        if taxonomy[category] == 0:
            errors.append(f"taxonomy category {category} is absent")
    for level, minimum in (("easy", 0.15), ("medium", 0.40), ("hard", 0.20)):
        if difficulty[level] / len(all_questions) < minimum:
            errors.append(f"difficulty {level} is underrepresented")

    normalized_queries: dict[str, str] = {}
    tokenized_queries: list[tuple[str, set[str]]] = []
    evidence_keys: set[tuple[str, str, int, int]] = set()
    for repo in suite.repositories:
        allowed_checkout_root = (
            project_root / "workspace" / "rag-eval-repositories"
        ).resolve()
        checkout = (project_root / repo.checkout_directory).resolve()
        try:
            checkout.relative_to(allowed_checkout_root)
        except ValueError:
            errors.append(
                f"{repo.repository_id}: checkout_directory escapes "
                "workspace/rag-eval-repositories"
            )
            continue
        tracked_files = _validate_repository(repo, checkout, errors)
        for question in repo.questions:
            normalized = _normalize_query(question.query)
            if normalized in normalized_queries:
                errors.append(
                    f"exact duplicate queries: {normalized_queries[normalized]} and {question.question_id}"
                )
            normalized_queries[normalized] = question.question_id
            tokens = set(normalized.split())
            for other_id, other_tokens in tokenized_queries:
                union = tokens | other_tokens
                similarity = len(tokens & other_tokens) / len(union) if union else 1.0
                if similarity >= 0.85:
                    errors.append(
                        f"near-duplicate queries ({similarity:.2f}): {other_id} and {question.question_id}"
                    )
            tokenized_queries.append((question.question_id, tokens))
            if require_accepted and question.review.status != "accepted":
                errors.append(f"{question.question_id}: review is not accepted")
            if question.review.reviewer == question.author:
                errors.append(
                    f"{question.question_id}: author cannot review their own question"
                )
            for target in question.relevant:
                key = (
                    repo.repository_id,
                    target.path,
                    target.start_line or 0,
                    target.end_line or 0,
                )
                if key in evidence_keys:
                    errors.append(
                        f"duplicate gold interval: {question.question_id} {target.path}"
                    )
                evidence_keys.add(key)
                _validate_target(
                    repo, checkout, tracked_files, question, target, errors
                )

    if errors:
        raise SuiteIntegrityError(
            "RAG suite integrity failed:\n- " + "\n- ".join(errors)
        )
    return {
        "questions": len(all_questions),
        "repositories": len(suite.repositories),
        "languages": sorted({repo.language for repo in suite.repositories}),
        "splits": dict(Counter(repo.split for repo in suite.repositories)),
        "taxonomy": dict(taxonomy),
        "difficulty": dict(difficulty),
        "review_gate": "accepted" if require_accepted else "not-enforced",
    }


def aggregate_suite_reports(
    suite: RAGEvaluationSuite,
    repository_reports: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute repository-macro metrics and stratified views from raw reports."""
    known = {repo.repository_id for repo in suite.repositories}
    selected_ids = set(repository_reports)
    if not selected_ids or not selected_ids <= known:
        raise SuiteIntegrityError(
            "reports must be a non-empty subset of suite repository IDs"
        )
    selected_repositories = [
        repo for repo in suite.repositories if repo.repository_id in selected_ids
    ]
    strategy_names = {
        name
        for report in repository_reports.values()
        for name in report.get("strategies", {})
    }
    question_metadata = {
        question.question_id: question
        for repo in selected_repositories
        for question in repo.questions
    }
    strategies: dict[str, Any] = {}
    for strategy in sorted(strategy_names):
        repo_metrics: dict[str, Any] = {}
        for repo in selected_repositories:
            entry = (
                repository_reports[repo.repository_id]
                .get("strategies", {})
                .get(strategy)
            )
            if entry is None:
                raise SuiteIntegrityError(
                    f"missing strategy {strategy} for {repo.repository_id}"
                )
            repo_metrics[repo.repository_id] = entry["metrics"]
        first_metrics = next(iter(repo_metrics.values()))
        recall_names = sorted(
            key for key in first_metrics if key.startswith("target_recall_at_")
        )
        hit_names = sorted(key for key in first_metrics if key.startswith("hit_at_"))
        numeric = tuple(recall_names + hit_names) + (
            "mrr",
            "contamination_rate",
            "empty_rate",
            "error_rate",
        )
        macro = {
            metric: statistics.fmean(
                float(values[metric]) for values in repo_metrics.values()
            )
            for metric in numeric
            if all(metric in values for values in repo_metrics.values())
        }
        by_language: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
        per_question: list[dict[str, Any]] = []
        for repo in selected_repositories:
            by_language[repo.language].append(repo_metrics[repo.repository_id])
            by_split[repo.split].append(repo_metrics[repo.repository_id])
            per_question.extend(repo_metrics[repo.repository_id]["per_question"])
        stratified: dict[str, Any] = {}
        for dimension in ("taxonomy", "difficulty"):
            groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for item in per_question:
                groups[
                    getattr(question_metadata[item["question_id"]], dimension)
                ].append(item)
            stratified[dimension] = {
                label: _question_group_metrics(items)
                for label, items in sorted(groups.items())
            }
        strategies[strategy] = {
            "repository_macro": macro,
            "repository_macro_confidence_intervals_95": {
                metric: _bootstrap_mean_ci(
                    [float(values[metric]) for values in repo_metrics.values()]
                )
                for metric in macro
            },
            "by_repository": repo_metrics,
            "question_micro": _question_group_metrics(per_question),
            "by_language": _macro_groups(by_language, macro),
            "by_split": _macro_groups(by_split, macro),
            "stratified": stratified,
        }
    paired: dict[str, Any] = {}
    for strategy, strategy_report in strategies.items():
        chunking = strategy.split(":", 1)[0]
        baseline = f"{chunking}:dense"
        if strategy == baseline or baseline not in strategies:
            continue
        current = _per_question_map(strategy_report)
        reference = _per_question_map(strategies[baseline])
        if set(current) != set(reference):
            raise SuiteIntegrityError(f"paired strategy IDs differ for {strategy}")
        paired[strategy] = {
            "baseline": baseline,
            "deltas": {
                label: _paired_delta(current, reference, field)
                for label, field in (
                    ("target_recall", "target_recall"),
                    ("hit", "hit"),
                    ("mrr", "reciprocal_rank"),
                    ("latency_ms", "latency_ms"),
                )
            },
        }
    return {
        "suite_id": suite.suite_id,
        "strategies": strategies,
        "paired_deltas": paired,
    }


def _macro_groups(
    groups: dict[str, list[dict[str, Any]]], template: dict[str, float]
) -> dict[str, Any]:
    return {
        key: {
            metric: statistics.fmean(float(item[metric]) for item in items)
            for metric in template
        }
        for key, items in groups.items()
    }


def _question_group_metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "questions": len(items),
        "target_recall": statistics.fmean(
            float(item["target_recall"]) for item in items
        ),
        "hit": statistics.fmean(float(item["hit"]) for item in items),
        "mrr": statistics.fmean(float(item["reciprocal_rank"]) for item in items),
        "contamination_rate": statistics.fmean(
            float(item.get("contamination_rate", 0.0)) for item in items
        ),
        "empty_rate": statistics.fmean(float(bool(item["empty"])) for item in items),
        "error_rate": statistics.fmean(float(bool(item["error"])) for item in items),
        "latency_ms": {
            "p50": _percentile([float(item["latency_ms"]) for item in items], 0.50),
            "p95": _percentile([float(item["latency_ms"]) for item in items], 0.95),
        },
    }


def _per_question_map(strategy_report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        item["question_id"]: item
        for metrics in strategy_report["by_repository"].values()
        for item in metrics["per_question"]
    }


def _paired_delta(
    current: dict[str, dict[str, Any]],
    reference: dict[str, dict[str, Any]],
    metric: str,
) -> dict[str, Any]:
    differences = [
        float(current[qid][metric]) - float(reference[qid][metric])
        for qid in sorted(current)
    ]
    return {
        "mean": statistics.fmean(differences),
        "confidence_interval_95": _bootstrap_mean_ci(differences),
    }


def _bootstrap_mean_ci(
    values: list[float], *, samples: int = 2_000
) -> dict[str, float]:
    generator = random.Random(23)
    means = sorted(
        statistics.fmean(generator.choice(values) for _ in values)
        for _ in range(samples)
    )
    return {"low": _percentile(means, 0.025), "high": _percentile(means, 0.975)}


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * quantile
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _validate_repository(
    repo: RepositoryDataset, checkout: Path, errors: list[str]
) -> set[str]:
    if not checkout.is_dir():
        errors.append(f"{repo.repository_id}: checkout is missing")
        return set()
    commands = {
        "revision": ["git", "rev-parse", "HEAD"],
        "tree": ["git", "rev-parse", "HEAD^{tree}"],
        "remote": ["git", "remote", "get-url", "origin"],
    }
    expected = {
        "revision": repo.revision,
        "tree": repo.tree_sha,
        "remote": repo.upstream_url,
    }
    for label, command in commands.items():
        result = subprocess.run(
            command, cwd=checkout, text=True, capture_output=True, check=False
        )
        actual = result.stdout.strip()
        if result.returncode != 0 or actual != expected[label]:
            errors.append(f"{repo.repository_id}: {label} mismatch")
    license_file = checkout / repo.license_path
    if (
        not license_file.is_file()
        or _sha256(license_file.read_bytes()) != repo.license_sha256
    ):
        errors.append(f"{repo.repository_id}: license evidence mismatch")
    tracked_result = subprocess.run(
        ["git", "ls-files", "-z"], cwd=checkout, capture_output=True, check=False
    )
    if tracked_result.returncode != 0:
        errors.append(f"{repo.repository_id}: cannot enumerate tracked files")
        return set()
    tracked_files = {
        item.decode("utf-8") for item in tracked_result.stdout.split(b"\0") if item
    }
    if any(path.startswith("benchmarks/rag/") for path in tracked_files):
        errors.append(
            f"{repo.repository_id}: indexed snapshot contains RAG benchmark files"
        )
    dirty_result = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=no"],
        cwd=checkout,
        text=True,
        capture_output=True,
        check=False,
    )
    if dirty_result.returncode != 0 or dirty_result.stdout:
        errors.append(f"{repo.repository_id}: tracked working tree is dirty")
    return tracked_files


def _validate_target(
    repo: RepositoryDataset,
    checkout: Path,
    tracked_files: set[str],
    question: SuiteQuestion,
    target: EvidenceTarget,
    errors: list[str],
) -> None:
    path = PurePosixPath(target.path)
    if path.is_absolute() or ".." in path.parts:
        errors.append(f"{question.question_id}: unsafe target path {target.path}")
        return
    source = checkout / target.path
    if target.path not in tracked_files:
        errors.append(
            f"{question.question_id}: target is not tracked at the pinned commit"
        )
        return
    if not source.is_file():
        errors.append(f"{question.question_id}: missing target {target.path}")
        return
    data = source.read_bytes()
    if _sha256(data) != target.file_sha256:
        errors.append(f"{question.question_id}: file hash mismatch for {target.path}")
        return
    lines = data.splitlines(keepends=True)
    start, end = target.start_line or 0, target.end_line or 0
    if start < 1 or end < start or end > len(lines):
        errors.append(f"{question.question_id}: invalid interval for {target.path}")
        return
    evidence = b"".join(lines[start - 1 : end])
    if _sha256(evidence) != target.evidence_sha256:
        errors.append(
            f"{question.question_id}: evidence hash mismatch for {target.path}"
        )
    symbol_leaf = re.split(r"[.:]", target.qualified_symbol)[-1]
    if not re.search(rb"\b" + re.escape(symbol_leaf.encode()) + rb"\b", evidence):
        errors.append(f"{question.question_id}: symbol is outside evidence interval")


def _normalize_query(query: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", query.lower()))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
