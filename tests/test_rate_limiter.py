"""Pacing: a semaphore caps concurrency, a token bucket caps throughput."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.core.config import Settings
from src.core.llm import LLMProvider
from src.core.model_routing import ModelRole, ProviderName
from src.core.rate_limiter import ProviderRateLimiter, RateLimitUnsatisfiable


def _limiter(**overrides: Any) -> ProviderRateLimiter:
    options: dict[str, Any] = {
        "tokens_per_minute": 6_000,
        "requests_per_minute": 60,
        "max_wait_seconds": 60.0,
    }
    options.update(overrides)
    return ProviderRateLimiter("test-pool", **options)


@pytest.mark.asyncio
async def test_a_call_within_the_allowance_is_not_delayed() -> None:
    limiter = _limiter()

    assert await limiter.acquire(1_000) == 0.0
    assert limiter.total_waits == 0


@pytest.mark.asyncio
async def test_the_allowance_is_spent_and_then_paced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fourth 2k call in a 6k/min pool must wait, not be refused."""
    limiter = _limiter(tokens_per_minute=6_000, requests_per_minute=0)
    slept: list[float] = []

    async def fake_sleep(delay: float) -> None:
        slept.append(delay)
        # Simulate time passing so the bucket really refills.
        limiter._token_bucket.available += delay * limiter._token_bucket.refill_per_second

    monkeypatch.setattr("src.core.rate_limiter.asyncio.sleep", fake_sleep)

    for _ in range(3):
        assert await limiter.acquire(2_000) == 0.0
    waited = await limiter.acquire(2_000)

    assert slept, "the fourth call must be paced rather than sent"
    assert waited > 0
    assert limiter.total_waits == 1
    # 2,000 tokens at 100 tokens/second is about 20 seconds.
    assert 15 <= waited <= 25


@pytest.mark.asyncio
async def test_requests_per_minute_is_enforced_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter = _limiter(tokens_per_minute=0, requests_per_minute=60)
    slept: list[float] = []

    async def fake_sleep(delay: float) -> None:
        slept.append(delay)
        limiter._request_bucket.available += (
            delay * limiter._request_bucket.refill_per_second
        )

    monkeypatch.setattr("src.core.rate_limiter.asyncio.sleep", fake_sleep)

    for _ in range(60):
        await limiter.acquire(1)
    await limiter.acquire(1)

    assert slept, "a pool with only an RPM limit must still pace"


@pytest.mark.asyncio
async def test_a_call_that_can_never_fit_fails_instead_of_hanging() -> None:
    limiter = _limiter(tokens_per_minute=4_000)

    with pytest.raises(RateLimitUnsatisfiable) as excinfo:
        await limiter.acquire(9_000)

    assert "cannot fit" in str(excinfo.value)


@pytest.mark.asyncio
async def test_waiting_longer_than_the_pacing_limit_is_refused() -> None:
    """Better to try another pool than to sleep past the run's budgets."""
    limiter = _limiter(tokens_per_minute=6_000, max_wait_seconds=5.0)

    await limiter.acquire(6_000)
    with pytest.raises(RateLimitUnsatisfiable):
        await limiter.acquire(6_000)


@pytest.mark.asyncio
async def test_concurrent_callers_cannot_overspend_the_same_allowance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The state is read and written across an await, so it needs a lock."""
    limiter = _limiter(tokens_per_minute=6_000, requests_per_minute=0)
    granted_without_waiting = 0

    async def caller() -> None:
        nonlocal granted_without_waiting
        waited = await limiter.acquire(2_000)
        if waited == 0.0:
            granted_without_waiting += 1

    async def fake_sleep(delay: float) -> None:
        # Do not refill: anything that has to wait stays waiting.
        raise asyncio.CancelledError

    monkeypatch.setattr("src.core.rate_limiter.asyncio.sleep", fake_sleep)
    results = await asyncio.gather(
        *(caller() for _ in range(6)), return_exceptions=True
    )

    # Exactly three 2,000-token calls fit in a 6,000-token allowance.
    assert granted_without_waiting == 3
    assert sum(isinstance(item, asyncio.CancelledError) for item in results) == 3


def test_each_pool_gets_its_own_allowance() -> None:
    provider = LLMProvider(
        Settings(
            llm_provider="groq",
            groq_api_key="gsk_primary",
            groq_secondary_api_key="gsk_second",
            nvidia_api_key="nvapi-test",
        )
    )

    snapshot = provider.rate_limiter_snapshot()

    assert {"groq", "groq_secondary", "nvidia"} <= set(snapshot)
    # Separate credentials, separate buckets: spending one must not spend another.
    assert (
        provider._rate_limiters[ProviderName.GROQ]
        is not provider._rate_limiters[ProviderName.GROQ_SECONDARY]
    )


def test_pacing_can_be_switched_off() -> None:
    provider = LLMProvider(
        Settings(
            llm_provider="groq",
            groq_api_key="gsk_primary",
            provider_rate_limit_enabled=False,
        )
    )

    assert provider.rate_limiter_snapshot() == {}


@pytest.mark.asyncio
async def test_a_paced_call_is_counted_in_task_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = LLMProvider(
        Settings(
            llm_provider="groq",
            groq_api_key="gsk_primary",
            groq_tokens_per_minute=1_000,
            groq_requests_per_minute=0,
            groq_fallback_to_ollama=False,
            # The second call needs most of a minute to refill, which is longer
            # than the default pacing limit allows.
            provider_rate_limit_max_wait_seconds=120,
        )
    )
    limiter = provider._rate_limiters[ProviderName.GROQ]

    async def fake_sleep(delay: float) -> None:
        limiter._token_bucket.available += delay * limiter._token_bucket.refill_per_second

    monkeypatch.setattr("src.core.rate_limiter.asyncio.sleep", fake_sleep)
    candidate = provider.router.route(ModelRole.CODING).candidates[0]

    await provider._pace(candidate, 900, "task-pace")
    await provider._pace(candidate, 900, "task-pace")

    metrics = provider.task_metrics_snapshot("task-pace")
    assert metrics["rate_limit_paced_calls"] == 1
    assert metrics["rate_limit_paced_ms"] > 0


@pytest.mark.asyncio
async def test_an_unservable_pool_is_skipped_for_the_next_one() -> None:
    """Pacing must route around a saturated pool, not stall the run on it."""
    provider = LLMProvider(
        Settings(
            llm_provider="groq",
            groq_api_key="gsk_primary",
            groq_secondary_api_key="gsk_second",
            # The primary pool can never fit a call this size; the secondary can.
            groq_tokens_per_minute=100,
            groq_secondary_tokens_per_minute=50_000,
            groq_fallback_to_ollama=False,
        )
    )
    attempted: list[ProviderName] = []

    async def call_candidate(candidate: Any, *args: Any, **kwargs: Any) -> Any:
        attempted.append(candidate.provider)
        return MagicMock(
            content="{}",
            tool_calls=[],
            model=candidate.model,
            usage={"prompt_tokens": 10, "completion_tokens": 10},
            cost_usd=0.0,
            metadata={},
        )

    provider._call_candidate = AsyncMock(side_effect=call_candidate)  # type: ignore[method-assign]
    route = provider.router.route(ModelRole.CODING)

    _, candidate, fallbacks, _ = await provider._execute_route(
        route.candidates,
        [{"role": "user", "content": "hello"}],
        None,
        "coding",
        1_000,
        1,
        "task-skip",
        500,
        False,
        2_000,
    )

    assert attempted == [ProviderName.GROQ_SECONDARY]
    assert candidate.provider == ProviderName.GROQ_SECONDARY
    assert fallbacks == 1


@pytest.mark.asyncio
async def test_pacing_reserves_an_expected_completion_not_the_maximum() -> None:
    """Reserving the output ceiling makes ordinary calls look unaffordable.

    A 4k prompt with a 4k max_tokens would need 8k of an 8k/min allowance, so a
    single ordinary call could never be paced through.
    """
    provider = LLMProvider(
        Settings(
            llm_provider="groq",
            groq_api_key="gsk_primary",
            groq_tokens_per_minute=8_000,
            groq_requests_per_minute=0,
            groq_fallback_to_ollama=False,
            llm_large_output_token_limit=4_096,
            provider_rate_limit_output_estimate=768,
        )
    )
    candidate = provider.router.route(ModelRole.CODING).candidates[0]

    # 4,000-token prompt: affordable with an expected completion, not with the max.
    await provider._pace(candidate, 4_000 + 768, "task-estimate")

    remaining = provider.rate_limiter_snapshot()["groq"]["available_tokens"]
    assert 3_000 <= remaining <= 3_300
