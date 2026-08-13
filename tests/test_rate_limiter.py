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
async def test_a_call_larger_than_the_allowance_is_still_attempted() -> None:
    """Refusing it client-side means it is never sent at all.

    Providers meter over a rolling window and often accept a burst, and a refusal
    is already handled by the 429 path.  Pacing spends what it has and lets the
    provider decide.
    """
    limiter = _limiter(tokens_per_minute=4_000, requests_per_minute=0)

    waited = await limiter.acquire(9_000)

    assert waited == 0.0
    assert limiter.snapshot()["available_tokens"] == pytest.approx(0.0, abs=1.0)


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
    """Only what the allowance holds is granted, however many callers arrive."""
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
async def test_a_pool_that_would_wait_too_long_is_skipped_for_the_next_one() -> None:
    """Pacing must route around a saturated pool, not stall the run on it."""
    provider = LLMProvider(
        Settings(
            llm_provider="groq",
            groq_api_key="gsk_primary",
            groq_secondary_api_key="gsk_second",
            groq_tokens_per_minute=3_000,
            groq_secondary_tokens_per_minute=50_000,
            groq_fallback_to_ollama=False,
            provider_rate_limit_max_wait_seconds=1,
        )
    )
    # Drain the primary so the next call would have to wait out a refill.
    await provider._rate_limiters[ProviderName.GROQ].acquire(3_000)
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


@pytest.mark.asyncio
async def test_a_condemned_pool_costs_neither_a_wait_nor_an_allowance() -> None:
    """An open breaker refuses in 0 ms, so pacing for it is pure waste."""
    provider = LLMProvider(
        Settings(
            llm_provider="groq",
            groq_api_key="gsk_primary",
            groq_secondary_api_key="gsk_second",
            groq_tokens_per_minute=8_000,
            groq_secondary_tokens_per_minute=8_000,
            groq_fallback_to_ollama=False,
        )
    )
    for _ in range(5):
        provider._groq_cb.record_failure()
    assert provider._groq_cb.state == "open"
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

    await provider._execute_route(
        route.candidates, [{"role": "user", "content": "hi"}], None, "coding",
        512, 1, "task-breaker", 400, False, 1_000,
    )

    assert attempted == [ProviderName.GROQ_SECONDARY]
    # The condemned pool's allowance is untouched.
    snapshot = provider.rate_limiter_snapshot()
    assert snapshot["groq"]["available_tokens"] == pytest.approx(8_000, abs=5)


@pytest.mark.asyncio
async def test_an_allowance_is_refunded_when_the_call_never_reached_the_provider() -> None:
    """Otherwise a transient outage paces the retries meant to recover from it."""
    provider = LLMProvider(
        Settings(
            llm_provider="groq",
            groq_api_key="gsk_primary",
            groq_tokens_per_minute=8_000,
            groq_fallback_to_ollama=False,
            llm_transient_retry_attempts=1,
        )
    )
    provider._call_candidate = AsyncMock(  # type: ignore[method-assign]
        side_effect=ConnectionError("connection reset")
    )
    route = provider.router.route(ModelRole.CODING)

    with pytest.raises(ConnectionError):
        await provider._execute_route(
            route.candidates, [{"role": "user", "content": "hi"}], None, "coding",
            512, 1, "task-refund", 1_000, False, 2_000,
        )

    remaining = provider.rate_limiter_snapshot()["groq"]["available_tokens"]
    assert remaining == pytest.approx(8_000, abs=5)


@pytest.mark.asyncio
async def test_a_rate_limited_call_keeps_its_debit() -> None:
    """The provider counted that one, so refunding it would overspend."""
    provider = LLMProvider(
        Settings(
            llm_provider="groq",
            groq_api_key="gsk_primary",
            groq_tokens_per_minute=8_000,
            groq_fallback_to_ollama=False,
            llm_transient_retry_attempts=1,
        )
    )

    error = RuntimeError("rate limited")
    error.status_code = 429  # type: ignore[attr-defined]
    provider._call_candidate = AsyncMock(side_effect=error)  # type: ignore[method-assign]
    route = provider.router.route(ModelRole.CODING)

    with pytest.raises(RuntimeError):
        await provider._execute_route(
            route.candidates, [{"role": "user", "content": "hi"}], None, "coding",
            512, 1, "task-429", 1_000, False, 2_000,
        )

    remaining = provider.rate_limiter_snapshot()["groq"]["available_tokens"]
    assert remaining < 7_500


@pytest.mark.asyncio
async def test_the_gateway_reserves_an_expected_completion_not_the_ceiling() -> None:
    """Exercised through _execute_route, so the policy itself is covered."""
    provider = LLMProvider(
        Settings(
            llm_provider="groq",
            groq_api_key="gsk_primary",
            groq_tokens_per_minute=8_000,
            groq_requests_per_minute=0,
            groq_fallback_to_ollama=False,
            provider_rate_limit_output_estimate=768,
        )
    )
    provider._call_candidate = AsyncMock(  # type: ignore[method-assign]
        return_value=MagicMock(
            content="{}", tool_calls=[], model="m",
            usage={"prompt_tokens": 10, "completion_tokens": 10},
            cost_usd=0.0, metadata={},
        )
    )
    route = provider.router.route(ModelRole.CODING)

    await provider._execute_route(
        route.candidates, [{"role": "user", "content": "hi"}], None, "coding",
        # A 4,096 ceiling must not be reserved; 768 must.
        4_096, 1, "task-estimate", 4_000, False, 8_000,
    )

    remaining = provider.rate_limiter_snapshot()["groq"]["available_tokens"]
    assert remaining == pytest.approx(8_000 - (4_000 + 768), abs=20)
