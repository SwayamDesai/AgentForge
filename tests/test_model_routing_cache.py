from __future__ import annotations

import pytest

from src.cache.inference import ExactInferenceCache
from src.core.config import Settings
from src.core.model_routing import ModelRole, ModelRouter, ProviderName, TokenBudgetExceeded, TokenLedger
from src.core.models import LLMResponse, ToolCall


def test_role_routes_and_fail_closed_missing_groq() -> None:
    settings = Settings(
        llm_provider="hybrid", groq_api_key="key", groq_model="cloud",
        groq_coding_model="coder", groq_summary_model="summary",
        ollama_summary_model="local-small",
    )
    router = ModelRouter(settings)
    assert router.route(ModelRole.CODING).candidates[0].model == "coder"
    assert router.route(ModelRole.REPAIR).candidates[0].model == "coder"
    assert router.route(ModelRole.SUMMARIZATION).candidates[0].provider == ProviderName.OLLAMA
    assert router.route(ModelRole.SUMMARIZATION).semantic_cache_allowed
    assert not router.route(ModelRole.CODING).exact_cache_allowed

    broken = ModelRouter(Settings(
        llm_provider="groq", groq_api_key="", groq_fallback_to_ollama=False
    ))
    with pytest.raises(RuntimeError, match="No configured model route"):
        broken.route(ModelRole.CODING)


def test_exact_cache_is_scoped_and_never_caches_code_or_tools() -> None:
    cache = ExactInferenceCache(ttl_seconds=60, max_entries=2)
    common = dict(
        provider="ollama", model="small", role=ModelRole.SUMMARIZATION,
        prompt_version="v1", messages=[{"role": "user", "content": "summarize"}],
        tools=None, response_schema=None,
    )
    key_a = cache.key(**common, repository_id="repo-a", revision="sha-1")
    key_b = cache.key(**common, repository_id="repo-b", revision="sha-1")
    assert key_a != key_b
    response = LLMResponse(content="summary", model="small", usage={}, cost_usd=0)
    assert cache.set(ModelRole.SUMMARIZATION, key_a, response)
    assert cache.get(ModelRole.SUMMARIZATION, key_a).content == "summary"
    assert not cache.set(ModelRole.CODING, key_a, response)
    tool_response = response.model_copy(update={"tool_calls": [ToolCall(tool_name="read_file", arguments={})]})
    assert not cache.set(ModelRole.SUMMARIZATION, key_b, tool_response)


@pytest.mark.asyncio
async def test_token_ledger_reservations_are_concurrency_safe_and_cleaned() -> None:
    ledger = TokenLedger(task_limit=100)
    first = await ledger.reserve("task", 20, 30)
    second = await ledger.reserve("task", 20, 30)
    with pytest.raises(TokenBudgetExceeded):
        await ledger.reserve("task", 1, 1)
    await ledger.settle(first, 20, 5)
    await ledger.settle(second, 20, 5)
    final = await ledger.finish_task("task")
    assert final.consumed_tokens == 50
    assert final.calls == 2
    assert ledger.snapshot("task").consumed_tokens == 0


@pytest.mark.asyncio
async def test_token_ledger_never_settles_beyond_hard_limit() -> None:
    ledger = TokenLedger(task_limit=100)
    reservation = await ledger.reserve("task", 40, 10)
    with pytest.raises(TokenBudgetExceeded):
        await ledger.settle(reservation, 150, 50)
    snapshot = ledger.snapshot("task")
    assert snapshot.consumed_tokens <= 100
    assert snapshot.observed_overshoot_tokens == 150
    with pytest.raises(TokenBudgetExceeded):
        await ledger.reserve("task", 51, 0)
