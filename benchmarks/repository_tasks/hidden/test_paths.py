from pathlib import Path

import pytest

from servicekit.paths import resolve_upload


def test_upload_path_cannot_escape_root(tmp_path: Path) -> None:
    assert resolve_upload(tmp_path, "images/a.png") == (tmp_path / "images/a.png").resolve()
    for value in ("../secret", "/etc/passwd", "images/../../secret"):
        with pytest.raises(ValueError):
            resolve_upload(tmp_path, value)
