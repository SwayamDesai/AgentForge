import pytest

from servicekit.retry import retry_call


def test_retry_call_retries_only_configured_exception() -> None:
    calls = []
    sleeps = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ValueError("temporary")
        return "ok"

    assert retry_call(flaky, attempts=3, exceptions=(ValueError,), sleep=sleeps.append) == "ok"
    assert len(calls) == 3
    with pytest.raises(TypeError):
        retry_call(lambda: (_ for _ in ()).throw(TypeError()), attempts=3, exceptions=(ValueError,))
