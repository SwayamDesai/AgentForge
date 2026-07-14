import pytest

from servicekit.pagination import paginate


def test_pagination_rejects_invalid_coordinates() -> None:
    with pytest.raises(ValueError):
        paginate([1], 0, 10)
    with pytest.raises(ValueError):
        paginate([1], 1, 0)
    assert paginate([1, 2, 3], 2, 2) == [3]
