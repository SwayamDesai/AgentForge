"""Transient retries are jittered so limited callers do not retry in lockstep."""

from __future__ import annotations

from src.core.llm import _RETRY_JITTER_RATIO, _jittered_delay


def test_zero_delay_stays_immediate() -> None:
    assert _jittered_delay(0) == 0.0
    assert _jittered_delay(-5) == 0.0


def test_jitter_never_shortens_the_delay_and_stays_bounded() -> None:
    samples = [_jittered_delay(2.0) for _ in range(200)]

    assert all(2.0 <= value <= 2.0 * (1 + _RETRY_JITTER_RATIO) for value in samples)


def test_repeated_retries_do_not_land_on_the_same_instant() -> None:
    """Identical inputs must not produce identical delays, or the herd re-forms."""
    samples = {_jittered_delay(1.0) for _ in range(50)}

    assert len(samples) > 1
