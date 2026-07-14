# RAG benchmark release policy

This policy was frozen before the first `python-repository-retrieval-v1` held-out run. Integrity failures block CI. Performance thresholds do not run in CI and must not be changed after viewing held-out results; changing them requires a new suite version and new held-out Python repositories.

## Selection protocol

1. Tune chunking, retrieval fusion, candidate count, and reranking only on the development repositories.
2. Freeze code, configuration, dependency lockfile, and index signatures.
3. Run the held-out repositories once for the release candidate.
4. Retain the complete raw report, suite SHA-256, exact index generations, dependency versions, and machine metadata.
5. If held-out evidence changes the system design, retire that held-out split into development and introduce unseen repositories before making another claim.

## Metrics and gates

The primary quality metric is repository-macro Target Recall@5. Question Hit@5 and MRR are secondary quality metrics. Repository-macro weighting prevents the largest source tree from dominating the claim.

Minimum held-out acceptance criteria for the development-selected `line:hybrid_rerank` strategy:

- repository-macro Target Recall@5: at least 0.65
- repository-macro Question Hit@5: at least 0.75
- repository-macro MRR: at least 0.45
- contamination rate: exactly 0
- query error rate: exactly 0
- empty result rate: at most 0.05

The release report must also disclose 95% bootstrap confidence intervals, every per-repository and per-language score, taxonomy and difficulty slices, and paired deltas against `ast:dense` and `line:dense`. A mean improvement is not called significant when its paired confidence interval includes zero.

Latency p50 and p95 are diagnostic only. They describe one local sequential run with retrieval caching disabled; they are not production throughput, concurrency, or service-level claims.
