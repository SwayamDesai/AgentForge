import pytest

from servicekit.parsing import parse_bool


def test_parse_bool_supports_explicit_values() -> None:
    for value in ("true", "TRUE", "1", "yes", "on"):
        assert parse_bool(value) is True
    for value in ("false", "FALSE", "0", "no", "off"):
        assert parse_bool(value) is False
    with pytest.raises(ValueError):
        parse_bool("maybe")
