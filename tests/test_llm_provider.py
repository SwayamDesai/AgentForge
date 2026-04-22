"""Tests for LLMProvider including circuit breaker logic."""

from __future__ import annotations

import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.core.config import Settings
from src.core.llm import CircuitBreaker, CircuitBreakerOpen, LLMProvider
from src.core.models import LLMResponse, ToolCall


# ── CircuitBreaker unit tests ─────────────────────────────────────────────────

class TestCircuitBreaker:
    def test_starts_closed(self) -> None:
        cb = CircuitBreaker("test")
        assert cb.state == CircuitBreaker._CLOSED
        assert cb.call_allowed() is True

    def test_opens_after_threshold_failures(self) -> None:
        cb = CircuitBreaker("test", failure_threshold=3, window_seconds=60, cooldown_seconds=30)
        for _ in range(3):
            cb.record_failure()
        assert cb.state == CircuitBreaker._OPEN
        assert cb.call_allowed() is False

    def test_half_opens_after_cooldown(self) -> None:
        cb = CircuitBreaker("test", failure_threshold=2, window_seconds=60, cooldown_seconds=0)
        cb.record_failure()
        cb.record_failure()
        assert cb.state == CircuitBreaker._OPEN
        # cooldown=0 so it should immediately half-open
        assert cb.call_allowed() is True
        assert cb.state == CircuitBreaker._HALF_OPEN

    def test_closes_on_success_from_half_open(self) -> None:
        cb = CircuitBreaker("test", failure_threshold=1, window_seconds=60, cooldown_seconds=0)
        cb.record_failure()
        cb.call_allowed()  # transition to HALF_OPEN
        cb.record_success()
        assert cb.state == CircuitBreaker._CLOSED

    def test_reopens_on_failure_from_half_open(self) -> None:
        cb = CircuitBreaker("test", failure_threshold=1, window_seconds=60, cooldown_seconds=0)
        cb.record_failure()
        cb.call_allowed()  # HALF_OPEN
        cb.record_failure()
        assert cb.state == CircuitBreaker._OPEN

    def test_failures_outside_window_are_pruned(self) -> None:
        cb = CircuitBreaker("test", failure_threshold=3, window_seconds=1, cooldown_seconds=30)
        # Manually set old failure times
        cb._failure_times.append(time.monotonic() - 2)  # outside 1s window
        cb._failure_times.append(time.monotonic() - 2)
        cb.record_failure()  # one fresh failure
        cb._prune_window()
        assert len(cb._failure_times) == 1
        assert cb.state == CircuitBreaker._CLOSED


# ── LLMProvider unit tests ─────────────────────────────────────────────────────

@pytest.fixture
def ollama_settings() -> Settings:
    return Settings(
        llm_provider="ollama",
        anthropic_api_key="",
        ollama_base_url="http://localhost:11434",
        ollama_coding_model="qwen2.5-coder:7b",
        ollama_embed_model="nomic-embed-text",
    )


@pytest.fixture
def claude_settings() -> Settings:
    return Settings(
        llm_provider="claude",
        anthropic_api_key="sk-ant-test-key",
        claude_model="claude-sonnet-4-20250514",
    )


class TestLLMProviderOllama:
    @pytest.mark.asyncio
    async def test_generate_ollama_basic(self, ollama_settings: Settings) -> None:
        """generate() with Ollama returns a populated LLMResponse."""
        fake_raw = {
            "message": {"content": "Hello from Ollama", "tool_calls": []},
            "prompt_eval_count": 10,
            "eval_count": 5,
            "total_duration": 100_000_000,
        }

        with patch("ollama.Client") as MockClient:
            instance = MockClient.return_value
            instance.chat.return_value = fake_raw

            provider = LLMProvider(ollama_settings)
            response = await provider.generate(
                [{"role": "user", "content": "hi"}],
                model_preference="local",
            )

        assert isinstance(response, LLMResponse)
        assert response.content == "Hello from Ollama"
        assert response.tool_calls == []
        assert response.cost_usd == 0.0

    @pytest.mark.asyncio
    async def test_generate_ollama_with_tool_calls(self, ollama_settings: Settings) -> None:
        """Tool calls from Ollama are parsed into ToolCall objects."""
        fake_raw = {
            "message": {
                "content": "",
                "tool_calls": [
                    {"function": {"name": "read_file", "arguments": {"file_path": "test.py"}}}
                ],
            },
            "prompt_eval_count": 20,
            "eval_count": 10,
        }

        with patch("ollama.Client") as MockClient:
            instance = MockClient.return_value
            instance.chat.return_value = fake_raw

            provider = LLMProvider(ollama_settings)
            response = await provider.generate(
                [{"role": "user", "content": "read the file"}],
                model_preference="local",
            )

        assert len(response.tool_calls) == 1
        assert response.tool_calls[0].tool_name == "read_file"
        assert response.tool_calls[0].arguments == {"file_path": "test.py"}

    @pytest.mark.asyncio
    async def test_embed_returns_vectors(self, ollama_settings: Settings) -> None:
        fake_embed = {"embeddings": [[0.1, 0.2, 0.3] * 256]}  # 768 floats

        with patch("ollama.Client") as MockClient:
            instance = MockClient.return_value
            instance.embed.return_value = fake_embed

            provider = LLMProvider(ollama_settings)
            vectors = await provider.embed(["test query"])

        assert len(vectors) == 1
        assert len(vectors[0]) == 768

    @pytest.mark.asyncio
    async def test_circuit_breaker_opens_on_repeated_failure(self, ollama_settings: Settings) -> None:
        """After 5 Ollama failures, circuit breaker opens and rejects calls."""
        with patch("ollama.Client") as MockClient:
            instance = MockClient.return_value
            instance.chat.side_effect = ConnectionError("Ollama is down")

            provider = LLMProvider(ollama_settings)
            provider._ollama_cb = CircuitBreaker("ollama", failure_threshold=3, window_seconds=60, cooldown_seconds=30)

            for _ in range(3):
                try:
                    await provider.generate([{"role": "user", "content": "hi"}])
                except Exception:
                    pass

            assert provider._ollama_cb.state == CircuitBreaker._OPEN


class TestToolSchemaConversion:
    def test_convert_tools_to_ollama_passthrough(self) -> None:
        tools = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {}}}]
        result = LLMProvider._convert_tools_to_ollama(tools)
        assert result == tools

    def test_convert_tools_to_ollama_from_simple_schema(self) -> None:
        tools = [{"name": "read_file", "description": "Read a file", "parameters": {"type": "object"}}]
        result = LLMProvider._convert_tools_to_ollama(tools)
        assert result[0]["type"] == "function"
        assert result[0]["function"]["name"] == "read_file"

    def test_convert_tools_to_claude(self) -> None:
        tools = [{"name": "write_file", "description": "Write a file", "parameters": {"type": "object"}}]
        result = LLMProvider._convert_tools_to_claude(tools)
        assert "input_schema" in result[0]
        assert result[0]["name"] == "write_file"
