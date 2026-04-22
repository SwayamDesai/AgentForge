"""HumanEval benchmark CLI.

Usage examples
--------------

# Run 20 problems through the multi-agent pipeline (server must be running):
    uv run python benchmarks/run.py --mode multi-agent --n 20

# Run 20 problems through the single-call baseline:
    uv run python benchmarks/run.py --mode baseline --n 20

# Run both and compare:
    uv run python benchmarks/run.py --mode both --n 20

# Run a specific slice (problems 40-59):
    uv run python benchmarks/run.py --mode multi-agent --n 20 --offset 40

# Save results to a custom directory:
    uv run python benchmarks/run.py --mode both --n 20 --out benchmarks/results/run1

Options
-------
--mode          multi-agent | baseline | both  (default: both)
--n             number of problems to run       (default: 20)
--offset        skip first N problems           (default: 0)
--api-url       API server URL                  (default: http://localhost:8000)
--workspace     workspace directory             (default: ./workspace)
--model         Anthropic model for baseline    (default: claude-haiku-4-5-20251001)
--concurrency   parallel tasks (multi-agent)    (default: 1)
--out           output directory for JSON       (default: benchmarks/results)
--no-save       print report but skip JSON save
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run HumanEval benchmark against multi-agent system and/or baseline."
    )
    p.add_argument("--mode", choices=["multi-agent", "baseline", "both"], default="both")
    p.add_argument("--direct", action="store_true", help="Run multi-agent in-process (no server needed, faster)")
    p.add_argument("--n", type=int, default=20, help="Number of problems")
    p.add_argument("--offset", type=int, default=0, help="Skip first N problems")
    p.add_argument("--api-url", default="http://localhost:8000")
    p.add_argument("--workspace", default="./workspace")
    p.add_argument("--model", default="claude-haiku-4-5-20251001", help="Baseline Anthropic model")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--out", default="benchmarks/results")
    p.add_argument("--no-save", action="store_true")
    return p.parse_args()


async def main() -> None:
    args = parse_args()

    # Import here so errors are visible early
    from benchmarks.humaneval import load_problems
    from benchmarks.evaluate import print_report
    from benchmarks.runner import MultiAgentRunner, DirectMultiAgentRunner, BaselineRunner

    print(f"Loading {args.n} HumanEval problems (offset={args.offset}) …")
    problems = load_problems(n=args.n, offset=args.offset)
    print(f"Loaded {len(problems)} problems.\n")

    multi_results: list[dict] | None = None
    baseline_results: list[dict] | None = None

    run_multi = args.mode in ("multi-agent", "both")
    run_base = args.mode in ("baseline", "both")

    if run_multi:
        if args.direct:
            print(f"── Multi-agent run (direct in-process) ──")
            runner = DirectMultiAgentRunner(workspace_dir=args.workspace)
        else:
            print(f"── Multi-agent run (api={args.api_url}, concurrency={args.concurrency}) ──")
            runner = MultiAgentRunner(
                api_url=args.api_url,
                workspace_dir=args.workspace,
                concurrency=args.concurrency,
            )
        multi_results = await runner.run(problems)
        print()

    if run_base:
        print(f"── Baseline run (model={args.model}, concurrency={args.concurrency}) ──")
        runner_b = BaselineRunner(model=args.model, concurrency=min(args.concurrency, 3))
        baseline_results = await runner_b.run(problems)
        print()

    # Report
    print_report(
        multi_results if multi_results is not None else [],
        baseline_results,
    )

    # Save
    if not args.no_save:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")

        if multi_results is not None:
            path = out_dir / f"multi_agent_{ts}.json"
            path.write_text(json.dumps(multi_results, indent=2))
            print(f"Multi-agent results → {path}")

        if baseline_results is not None:
            path = out_dir / f"baseline_{ts}.json"
            path.write_text(json.dumps(baseline_results, indent=2))
            print(f"Baseline results    → {path}")


if __name__ == "__main__":
    asyncio.run(main())
