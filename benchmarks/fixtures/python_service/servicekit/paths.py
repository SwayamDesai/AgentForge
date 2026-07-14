from pathlib import Path


def resolve_upload(root: Path, user_path: str) -> Path:
    """Resolve an upload path below root."""
    return (root / user_path).resolve()
