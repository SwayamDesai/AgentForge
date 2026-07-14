#!/usr/bin/env python3
"""Fetch exact upstream snapshots required by a multi-repository RAG suite."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import click

from src.rag.evaluation_suite import load_suite, validate_suite


@click.command()
@click.argument(
    "suite_path", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
def main(suite_path: Path) -> None:
    """Clone or update every immutable repository in SUITE_PATH."""
    root = Path(__file__).resolve().parents[1]
    suite = load_suite(suite_path)
    for repository in suite.repositories:
        destination = root / repository.checkout_directory
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            _run(
                [
                    "git",
                    "clone",
                    "--filter=blob:none",
                    "--no-checkout",
                    repository.upstream_url,
                    str(destination),
                ]
            )
        _run(
            [
                "git",
                "-C",
                str(destination),
                "remote",
                "set-url",
                "origin",
                repository.upstream_url,
            ]
        )
        _run(
            [
                "git",
                "-C",
                str(destination),
                "fetch",
                "--depth=1",
                "origin",
                repository.revision,
            ]
        )
        _run(
            ["git", "-C", str(destination), "checkout", "--detach", repository.revision]
        )
        click.echo(f"Prepared {repository.name} at {repository.revision}")
    summary = validate_suite(suite, project_root=root, require_accepted=False)
    click.echo(
        f"Verified {summary['repositories']} snapshots for {summary['questions']} questions"
    )


def _run(arguments: list[str]) -> None:
    result = subprocess.run(
        arguments, text=True, capture_output=True, timeout=180, check=False
    )
    if result.returncode != 0:
        raise click.ClickException((result.stderr or result.stdout).strip()[:1000])


if __name__ == "__main__":
    main()
