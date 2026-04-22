"""HumanEval dataset loader.

Downloads HumanEval.jsonl.gz from the official repo on first use and caches
it in benchmarks/data/. Returns a list of problem dicts with keys:
    task_id, prompt, canonical_solution, test, entry_point
"""

from __future__ import annotations

import gzip
import json
import urllib.request
from pathlib import Path
from typing import Any

_DATA_DIR = Path(__file__).parent / "data"
_CACHE = _DATA_DIR / "HumanEval.jsonl.gz"
_URL = "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz"


def load_problems(n: int | None = None, offset: int = 0) -> list[dict[str, Any]]:
    """Return up to *n* HumanEval problems starting at *offset*.

    Downloads the dataset if not already cached locally.
    n=None means all 164 problems.
    """
    _ensure_downloaded()

    problems: list[dict[str, Any]] = []
    with gzip.open(_CACHE, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                problems.append(json.loads(line))

    problems = problems[offset:]
    if n is not None:
        problems = problems[:n]
    return problems


def _ensure_downloaded() -> None:
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    if _CACHE.exists():
        return
    print(f"Downloading HumanEval dataset → {_CACHE}")
    urllib.request.urlretrieve(_URL, _CACHE)
    print("Download complete.")
