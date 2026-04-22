"""GitHub MCP server — exposes GitHub operations as MCP tools.

Run as a subprocess via stdio transport:
    GITHUB_TOKEN=ghp_... python -m src.mcp.servers.github_server

Exposes tools:
    list_repos, create_repo, get_file, create_or_update_file,
    create_pull_request, list_pull_requests, list_issues, create_issue,
    push_workspace_files, get_repo_info
"""

from __future__ import annotations

import base64
import os
import sys
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("github")

# ── GitHub client (lazy init) ─────────────────────────────────────────────────

_gh: Any = None
_workspace: Path = Path("./workspace").resolve()


def _get_github() -> Any:
    global _gh
    if _gh is None:
        token = os.environ.get("GITHUB_TOKEN", "")
        if not token:
            raise RuntimeError(
                "GITHUB_TOKEN environment variable is not set. "
                "Create a token at https://github.com/settings/tokens"
            )
        from github import Github
        _gh = Github(token)
    return _gh


def _get_repo(repo_name: str) -> Any:
    """Return a PyGithub Repository object for 'owner/repo' or 'repo'."""
    gh = _get_github()
    if "/" not in repo_name:
        user = gh.get_user()
        return user.get_repo(repo_name)
    return gh.get_repo(repo_name)


# ── Tools ─────────────────────────────────────────────────────────────────────

@mcp.tool()
def get_authenticated_user() -> str:
    """Return the login name of the authenticated GitHub user."""
    gh = _get_github()
    return gh.get_user().login


@mcp.tool()
def list_repos(visibility: str = "all") -> list[dict[str, Any]]:
    """List repositories for the authenticated user.

    Args:
        visibility: 'all', 'public', or 'private'.
    """
    gh = _get_github()
    user = gh.get_user()
    repos = []
    for repo in user.get_repos(type=visibility):
        repos.append({
            "name": repo.full_name,
            "description": repo.description or "",
            "private": repo.private,
            "url": repo.html_url,
            "default_branch": repo.default_branch,
            "language": repo.language or "",
        })
    return repos


@mcp.tool()
def create_repo(
    name: str,
    description: str = "",
    private: bool = False,
    auto_init: bool = True,
) -> dict[str, Any]:
    """Create a new GitHub repository.

    Args:
        name: Repository name (no spaces).
        description: Short description.
        private: Create as private repository.
        auto_init: Initialise with a README.
    """
    gh = _get_github()
    user = gh.get_user()
    repo = user.create_repo(
        name=name,
        description=description,
        private=private,
        auto_init=auto_init,
    )
    return {
        "full_name": repo.full_name,
        "url": repo.html_url,
        "clone_url": repo.clone_url,
        "ssh_url": repo.ssh_url,
    }


@mcp.tool()
def get_repo_info(repo_name: str) -> dict[str, Any]:
    """Get metadata about a repository.

    Args:
        repo_name: 'owner/repo' or just 'repo' for authenticated user's repo.
    """
    repo = _get_repo(repo_name)
    return {
        "full_name": repo.full_name,
        "description": repo.description or "",
        "url": repo.html_url,
        "default_branch": repo.default_branch,
        "language": repo.language or "",
        "stars": repo.stargazers_count,
        "forks": repo.forks_count,
        "open_issues": repo.open_issues_count,
    }


@mcp.tool()
def get_file(repo_name: str, file_path: str, ref: str = "") -> str:
    """Get the content of a file from a repository.

    Args:
        repo_name: 'owner/repo'.
        file_path: Path inside the repository, e.g. 'src/main.py'.
        ref: Branch, tag, or commit SHA (default: repo's default branch).
    """
    repo = _get_repo(repo_name)
    kwargs: dict[str, Any] = {}
    if ref:
        kwargs["ref"] = ref
    contents = repo.get_contents(file_path, **kwargs)
    if isinstance(contents, list):
        raise ValueError(f"'{file_path}' is a directory, not a file")
    return base64.b64decode(contents.content).decode("utf-8", errors="replace")


@mcp.tool()
def create_or_update_file(
    repo_name: str,
    file_path: str,
    content: str,
    commit_message: str,
    branch: str = "",
) -> dict[str, Any]:
    """Create or update a single file in a repository.

    Args:
        repo_name: 'owner/repo'.
        file_path: Path inside the repository.
        content: Text content of the file.
        commit_message: Git commit message.
        branch: Target branch (default: repo's default branch).
    """
    repo = _get_repo(repo_name)
    target_branch = branch or repo.default_branch
    encoded = base64.b64encode(content.encode()).decode()

    # Check if file exists already
    try:
        existing = repo.get_contents(file_path, ref=target_branch)
        result = repo.update_file(
            path=file_path,
            message=commit_message,
            content=encoded,
            sha=existing.sha,  # type: ignore[union-attr]
            branch=target_branch,
        )
        action = "updated"
    except Exception:
        result = repo.create_file(
            path=file_path,
            message=commit_message,
            content=encoded,
            branch=target_branch,
        )
        action = "created"

    return {
        "action": action,
        "file_path": file_path,
        "commit_sha": result["commit"].sha,
        "commit_url": result["commit"].html_url,
    }


@mcp.tool()
def push_workspace_files(
    repo_name: str,
    commit_message: str,
    branch: str = "",
    file_pattern: str = "*.py",
) -> dict[str, Any]:
    """Push all files matching a pattern from the local workspace to GitHub.

    Args:
        repo_name: 'owner/repo'.
        commit_message: Git commit message applied to each file.
        branch: Target branch (default: repo's default branch).
        file_pattern: Glob pattern to select files (default: '*.py').
    """
    pushed: list[str] = []
    failed: list[str] = []

    for path in sorted(_workspace.rglob(file_pattern)):
        if not path.is_file():
            continue
        rel = str(path.relative_to(_workspace))
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
            create_or_update_file(repo_name, rel, content, commit_message, branch)
            pushed.append(rel)
        except Exception as exc:
            failed.append(f"{rel}: {exc}")

    return {"pushed": pushed, "failed": failed, "total": len(pushed)}


@mcp.tool()
def create_pull_request(
    repo_name: str,
    title: str,
    body: str,
    head: str,
    base: str = "",
) -> dict[str, Any]:
    """Open a pull request.

    Args:
        repo_name: 'owner/repo'.
        title: PR title.
        body: PR description (supports Markdown).
        head: Branch containing changes.
        base: Target branch (default: repo's default branch).
    """
    repo = _get_repo(repo_name)
    target_base = base or repo.default_branch
    pr = repo.create_pull(title=title, body=body, head=head, base=target_base)
    return {
        "number": pr.number,
        "title": pr.title,
        "url": pr.html_url,
        "state": pr.state,
    }


@mcp.tool()
def list_pull_requests(repo_name: str, state: str = "open") -> list[dict[str, Any]]:
    """List pull requests for a repository.

    Args:
        repo_name: 'owner/repo'.
        state: 'open', 'closed', or 'all'.
    """
    repo = _get_repo(repo_name)
    return [
        {
            "number": pr.number,
            "title": pr.title,
            "url": pr.html_url,
            "state": pr.state,
            "author": pr.user.login,
            "head": pr.head.ref,
            "base": pr.base.ref,
        }
        for pr in repo.get_pulls(state=state)
    ]


@mcp.tool()
def list_issues(repo_name: str, state: str = "open") -> list[dict[str, Any]]:
    """List issues for a repository.

    Args:
        repo_name: 'owner/repo'.
        state: 'open', 'closed', or 'all'.
    """
    repo = _get_repo(repo_name)
    return [
        {
            "number": issue.number,
            "title": issue.title,
            "url": issue.html_url,
            "state": issue.state,
            "author": issue.user.login,
            "labels": [lbl.name for lbl in issue.labels],
        }
        for issue in repo.get_issues(state=state)
        if not issue.pull_request  # exclude PRs from issue list
    ]


@mcp.tool()
def create_issue(
    repo_name: str,
    title: str,
    body: str = "",
    labels: list[str] | None = None,
) -> dict[str, Any]:
    """Create a new issue in a repository.

    Args:
        repo_name: 'owner/repo'.
        title: Issue title.
        body: Issue description (supports Markdown).
        labels: List of label names to apply.
    """
    repo = _get_repo(repo_name)
    kwargs: dict[str, Any] = {}
    if labels:
        kwargs["labels"] = labels
    issue = repo.create_issue(title=title, body=body, **kwargs)
    return {
        "number": issue.number,
        "title": issue.title,
        "url": issue.html_url,
    }


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) > 1:
        _workspace = Path(sys.argv[1]).resolve()
    mcp.run(transport="stdio")
