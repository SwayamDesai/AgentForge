import pytest

from servicekit.batching import batched


def test_batched_is_lazy_and_validates_size() -> None:
    assert list(batched(iter(range(5)), 2)) == [(0, 1), (2, 3), (4,)]
    with pytest.raises(ValueError):
        list(batched([1], 0))
