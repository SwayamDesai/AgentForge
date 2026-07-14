# Repository retrieval evaluation

`agentforge_v1.json` is a five-question, commit-pinned smoke set. It catches retrieval regressions and validates the evaluation pipeline; it is not large enough to support a general performance claim.

Run it with the configured repository ID returned by `GET /repositories`:

```bash
uv run python scripts/evaluate_rag.py benchmarks/rag/agentforge_v1.json \
  --configured-repository-id REPOSITORY_ID
```

The July 14, 2026 local smoke run used the pinned repository commit, `nomic-embed-text`, Qdrant 1.17.1, K=5, 30 candidates, one warmup query per strategy, and disabled result caching:

| Chunking | Retrieval | Recall@5 | MRR | Contamination | p50 latency |
|---|---:|---:|---:|---:|---:|
| Line windows | Dense | 0.80 | 0.333 | 0.00 | 35.8 ms |
| Line windows | Dense + BM25 (RRF) | 0.80 | 0.417 | 0.00 | 35.4 ms |
| Line windows | Hybrid + reranker v2 | 1.00 | 0.473 | 0.00 | 40.8 ms |
| AST symbols | Dense | 0.40 | 0.300 | 0.00 | 31.4 ms |
| AST symbols | Dense + BM25 (RRF) | 0.80 | 0.550 | 0.00 | 29.9 ms |
| AST symbols | Hybrid + reranker v2 | 1.00 | 0.667 | 0.00 | 34.2 ms |

Generated reports remain local under `benchmarks/results/` and contain raw per-query evidence plus full configuration.

## Python multi-repository benchmark

`suites/python_v1.json` is the performance benchmark. It contains 52 curated questions over exact upstream snapshots of four independent Python projects: HTTPX, Click, Tenacity, and Rich. Each repository contributes 13 questions, so repository size cannot dominate the score. The benchmark intentionally makes claims only about Python retrieval.

The design deliberately separates repositories used during retrieval tuning from repositories used for final claims:

- Development: HTTPX and Click
- Held out: Tenacity and Rich

Every question records taxonomy, difficulty, author, independent review state, a source-grounded rationale, qualified symbols, exact line ranges, full-file hashes, and evidence-range hashes. The release gate verifies upstream URL, commit, Git tree, license evidence, tracked paths, query uniqueness, category balance, and review acceptance. An unreviewed suite fails closed.

Prepare the exact snapshots and run the integrity tests:

```bash
uv run python scripts/prepare_rag_suite.py benchmarks/rag/suites/python_v1.json
uv run pytest tests/test_rag_evaluation.py tests/test_rag_evaluation_suite.py
```

Run development experiments while tuning retrieval:

```bash
uv run python scripts/evaluate_rag_suite.py \
  benchmarks/rag/suites/python_v1.json --split development
```

Run the held-out split only for a frozen candidate. Every split report contains repository-macro, question-micro, taxonomy, difficulty, deterministic bootstrap confidence intervals, paired strategy deltas, and raw results for every query. The held-out report is complete on its own; it does not require rerunning with `--split all`.

Evaluation caching is disabled to measure retrieval behavior consistently. Indexing still reuses content-addressed embeddings and batched vector writes for unchanged files. Reported latency is a controlled local benchmark, not a production throughput or concurrency claim.

Do not tune chunking, fusion, or reranking against the held-out repositories. If those repositories influence a design decision, promote them into development and replace them with new unseen repositories before making another held-out claim.

The pre-registered selection protocol and acceptance thresholds are in [`RELEASE_POLICY.md`](RELEASE_POLICY.md).

## First accepted-suite result

The development split selected `line:hybrid_rerank` before the held-out repositories were run. Retrieval caching was disabled and the local `nomic-embed-text` model supplied embeddings.

| Split | Target Recall@5 | Question Hit@5 | MRR | Contamination | Errors | p50 |
|---|---:|---:|---:|---:|---:|---:|
| Development (HTTPX, Click) | 0.853 | 0.923 | 0.747 | 0.000 | 0.000 | 40.3 ms |
| Held out (Tenacity, Rich) | 0.731 | 0.731 | 0.578 | 0.000 | 0.000 | 38.7 ms |

This is a useful but not fully passing release candidate. It passed the pre-registered Target Recall@5, MRR, contamination, error, and empty-result gates. Question Hit@5 was 0.731, below the frozen 0.75 gate. The threshold was not weakened after seeing the result. Any retrieval changes must be developed on the development split and evaluated against new unseen Python repositories in the next benchmark version.

The result also showed that the current AST reranker underperforms line-window hybrid retrieval. AST indexing remains an ablation option, while the evidence-selected production default is line-window hybrid reranking.
