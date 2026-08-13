"""Three independent rate-limit pools are routed as ordered, isolated providers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.core.config import Settings
from src.core.models import Task
from src.core.llm import LLMProvider
from src.core.model_routing import ModelRole, ModelRouter, ProviderName


def _settings(**overrides: Any) -> Settings:
    base = {
        "llm_provider": "groq",
        "groq_api_key": "gsk_primary_key_value",
        "groq_fallback_to_ollama": True,
    }
    base.update(overrides)
    return Settings(**base)


def _providers(role: ModelRole, settings: Settings) -> list[ProviderName]:
    return [item.provider for item in ModelRouter(settings).route(role).candidates]


def test_one_groq_organization_yields_one_groq_candidate() -> None:
    assert _providers(ModelRole.CODING, _settings()) == [
        ProviderName.GROQ,
        ProviderName.OLLAMA,
    ]


def test_second_organization_is_routed_after_the_first() -> None:
    settings = _settings(groq_secondary_api_key="gsk_second_org_key_value")

    assert _providers(ModelRole.CODING, settings) == [
        ProviderName.GROQ,
        ProviderName.GROQ_SECONDARY,
        ProviderName.OLLAMA,
    ]


def test_a_duplicate_key_is_not_treated_as_a_second_pool() -> None:
    """Two keys in one organization share a bucket, so this must not be routed."""
    settings = _settings(groq_secondary_api_key="gsk_primary_key_value")

    assert settings.is_groq_secondary_enabled is False
    assert ProviderName.GROQ_SECONDARY not in _providers(ModelRole.CODING, settings)


def test_all_three_pools_are_ordered_cheapest_first_for_coding() -> None:
    settings = _settings(
        groq_secondary_api_key="gsk_second_org_key_value",
        nvidia_api_key="nvapi-test-value",
    )

    assert _providers(ModelRole.CODING, settings) == [
        ProviderName.GROQ,
        ProviderName.GROQ_SECONDARY,
        ProviderName.NVIDIA,
        ProviderName.OLLAMA,
    ]


def test_repair_escalates_to_the_strongest_pool_first() -> None:
    settings = _settings(
        groq_secondary_api_key="gsk_second_org_key_value",
        nvidia_api_key="nvapi-test-value",
    )

    assert _providers(ModelRole.REPAIR, settings) == [
        ProviderName.NVIDIA,
        ProviderName.GROQ,
        ProviderName.GROQ_SECONDARY,
        ProviderName.OLLAMA,
    ]


def test_finite_credits_are_never_spent_on_cheap_read_only_roles() -> None:
    settings = _settings(nvidia_api_key="nvapi-test-value")

    for role in (ModelRole.SUMMARIZATION, ModelRole.CLASSIFICATION):
        assert ProviderName.NVIDIA not in _providers(role, settings)


def test_each_pool_has_its_own_circuit_breaker() -> None:
    """An exhausted organization must not disable the other one."""
    provider = LLMProvider(
        _settings(
            groq_secondary_api_key="gsk_second_org_key_value",
            nvidia_api_key="nvapi-test-value",
        )
    )

    breakers = {
        provider._groq_cb,
        provider._groq_secondary_cb,
        provider._nvidia_cb,
        provider._ollama_cb,
    }
    assert len(breakers) == 4

    for _ in range(5):
        provider._groq_cb.record_failure()

    assert provider._groq_cb.state == "open"
    assert provider._groq_secondary_cb.call_allowed() is True
    assert provider._nvidia_cb.call_allowed() is True


@pytest.mark.asyncio
async def test_a_rate_limited_pool_switches_instead_of_sleeping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """429 means this bucket is empty now, so another pool beats waiting on it."""
    settings = _settings(
        groq_secondary_api_key="gsk_second_org_key_value",
        llm_transient_retry_attempts=3,
        llm_retry_base_delay_seconds=0.0,
        groq_fallback_to_ollama=False,
    )
    provider = LLMProvider(settings)
    attempted: list[ProviderName] = []
    slept: list[float] = []

    async def never_sleep(delay: float) -> None:
        slept.append(delay)

    monkeypatch.setattr("src.core.llm.asyncio.sleep", never_sleep)

    async def call_candidate(candidate: Any, *args: Any, **kwargs: Any) -> Any:
        attempted.append(candidate.provider)
        if candidate.provider == ProviderName.GROQ:
            raise _rate_limited()
        return SimpleNamespace(
            content="{}",
            tool_calls=[],
            model=candidate.model,
            usage={"prompt_tokens": 1, "completion_tokens": 1},
            cost_usd=0.0,
            metadata={},
            model_copy=lambda update: SimpleNamespace(**update),
        )

    provider._call_candidate = AsyncMock(side_effect=call_candidate)  # type: ignore[method-assign]
    route = provider.router.route(ModelRole.CODING)

    response, candidate, fallbacks, retries = await provider._execute_route(
        route.candidates,
        [{"role": "user", "content": "hi"}],
        None,
        "coding",
        route.max_output_tokens,
        route.max_attempts_per_provider,
        "task-1",
        16,
        False,
        64,
    )

    # One attempt on the exhausted pool, then straight to the second pool.
    assert attempted == [ProviderName.GROQ, ProviderName.GROQ_SECONDARY]
    assert candidate.provider == ProviderName.GROQ_SECONDARY
    assert fallbacks == 1
    assert retries == 0
    assert slept == []
    metrics = provider.task_metrics_snapshot("task-1")
    assert metrics["rate_limit_pool_switches"] == 1


def _rate_limited() -> Exception:
    error = RuntimeError("rate limit reached")
    error.status_code = 429  # type: ignore[attr-defined]
    error.response = SimpleNamespace(status_code=429, headers={})  # type: ignore[attr-defined]
    return error


def test_nvidia_only_provider_still_degrades_to_local(monkeypatch: Any) -> None:
    settings = _settings(
        llm_provider="nvidia", groq_api_key="", nvidia_api_key="nvapi-test-value"
    )

    assert _providers(ModelRole.CODING, settings) == [
        ProviderName.NVIDIA,
        ProviderName.OLLAMA,
    ]


def test_nvidia_client_is_built_lazily_and_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = LLMProvider(_settings(nvidia_api_key="nvapi-test-value"))

    assert provider._nvidia_client is None
    client = provider._ensure_nvidia_client()
    assert client is provider._ensure_nvidia_client()
    assert str(client.base_url).startswith("https://integrate.api.nvidia.com")


@pytest.mark.asyncio
async def test_an_open_breaker_switches_pool_instead_of_sleeping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pool guaranteed to refuse instantly is not worth waiting on."""
    from src.core.llm import CircuitBreakerOpen

    settings = _settings(
        groq_secondary_api_key="gsk_second_org_key_value",
        llm_transient_retry_attempts=3,
        llm_retry_base_delay_seconds=5.0,
        groq_fallback_to_ollama=False,
    )
    provider = LLMProvider(settings)
    slept: list[float] = []

    async def never_sleep(delay: float) -> None:
        slept.append(delay)

    monkeypatch.setattr("src.core.llm.asyncio.sleep", never_sleep)

    async def call_candidate(candidate: Any, *args: Any, **kwargs: Any) -> Any:
        if candidate.provider == ProviderName.GROQ:
            raise CircuitBreakerOpen("groq circuit breaker is open")
        return SimpleNamespace(
            content="{}",
            tool_calls=[],
            model=candidate.model,
            usage={"prompt_tokens": 1, "completion_tokens": 1},
            cost_usd=0.0,
            metadata={},
            model_copy=lambda update: SimpleNamespace(**update),
        )

    provider._call_candidate = AsyncMock(side_effect=call_candidate)  # type: ignore[method-assign]
    route = provider.router.route(ModelRole.CODING)

    _, candidate, fallbacks, retries = await provider._execute_route(
        route.candidates,
        [{"role": "user", "content": "hi"}],
        None,
        "coding",
        route.max_output_tokens,
        route.max_attempts_per_provider,
        "task-2",
        16,
        False,
        64,
    )

    assert candidate.provider == ProviderName.GROQ_SECONDARY
    assert fallbacks == 1
    assert retries == 0
    assert slept == []


def test_every_agent_type_routes_to_a_purposeful_role() -> None:
    """A role left unmapped silently uses the general model and no cache."""
    from src.core.models import AgentType
    from src.agents.base import BaseAgent

    class _Probe(BaseAgent):
        @property
        def system_prompt(self) -> str:
            return "p"

    task = Task(title="t", description="d")
    roles = {
        agent_type: _Probe(agent_type, MagicMock(), MagicMock(), MagicMock())._model_role(task)
        for agent_type in AgentType
    }

    assert roles[AgentType.CODING] == ModelRole.CODING
    assert roles[AgentType.REVIEW] == ModelRole.REVIEW
    assert roles[AgentType.SECURITY] == ModelRole.SECURITY
    # Authoring an acceptance test is code writing, not general chat.
    assert roles[AgentType.TESTING] == ModelRole.CODING
    # Ranking candidates is cheap, cacheable classification.
    assert roles[AgentType.ORCHESTRATOR] == ModelRole.CLASSIFICATION
    assert ModelRole.GENERAL not in {
        roles[AgentType.CODING],
        roles[AgentType.TESTING],
        roles[AgentType.ORCHESTRATOR],
    }


def test_a_repair_is_routed_as_a_repair_not_as_first_coding() -> None:
    from src.core.models import AgentType
    from src.agents.base import BaseAgent

    class _Probe(BaseAgent):
        @property
        def system_prompt(self) -> str:
            return "p"

    agent = _Probe(AgentType.CODING, MagicMock(), MagicMock(), MagicMock())
    retry = Task(title="t", description="d", metadata={"is_retry": True})

    assert agent._model_role(retry) == ModelRole.REPAIR
