"""Hybrid LLM provider — routes to Ollama (free) or Claude ($) based on config.

Patterns implemented
--------------------
Circuit Breaker  — after 5 failures in 60 s the circuit opens; single test call
                   after a 30 s cooldown (half-open); closes on success.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import Any

import structlog

from src.core.config import Settings
from src.core.models import LLMResponse, ToolCall

logger = structlog.get_logger(__name__)

# Claude Sonnet pricing (USD per 1 M tokens)
_CLAUDE_INPUT_COST_PER_M = 3.0
_CLAUDE_OUTPUT_COST_PER_M = 15.0
_CLAUDE_CACHE_WRITE_COST_PER_M = 3.75   # first write to cache (1.25x input)
_CLAUDE_CACHE_READ_COST_PER_M = 0.30    # cache hit (0.1x input — 90% saving)

# ── Circuit Breaker constants ─────────────────────────────────────────────────
_CB_FAILURE_THRESHOLD = 5      # open after this many failures …
_CB_WINDOW_SECONDS = 60        # … within this rolling window
_CB_COOLDOWN_SECONDS = 30      # stay open for this long before half-opening


class CircuitBreakerOpen(Exception):
    """Raised when a circuit breaker is open and calls are rejected."""


class CircuitBreaker:
    """Per-provider circuit breaker.

    States:
      CLOSED    — normal operation
      OPEN      — rejecting calls immediately
      HALF_OPEN — allowing one test call through
    """

    _CLOSED = "closed"
    _OPEN = "open"
    _HALF_OPEN = "half_open"

    def __init__(
        self,
        name: str,
        failure_threshold: int = _CB_FAILURE_THRESHOLD,
        window_seconds: float = _CB_WINDOW_SECONDS,
        cooldown_seconds: float = _CB_COOLDOWN_SECONDS,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.window_seconds = window_seconds
        self.cooldown_seconds = cooldown_seconds
        self._state = self._CLOSED
        self._failure_times: deque[float] = deque()
        self._opened_at: float = 0.0

    @property
    def state(self) -> str:
        return self._state

    def _prune_window(self) -> None:
        cutoff = time.monotonic() - self.window_seconds
        while self._failure_times and self._failure_times[0] < cutoff:
            self._failure_times.popleft()

    def call_allowed(self) -> bool:
        """Return True if a call may proceed."""
        if self._state == self._CLOSED:
            return True
        if self._state == self._OPEN:
            if time.monotonic() - self._opened_at >= self.cooldown_seconds:
                self._state = self._HALF_OPEN
                logger.info("circuit_breaker_half_open", provider=self.name)
                return True
            return False
        # HALF_OPEN — only one probe at a time
        return True

    def record_success(self) -> None:
        if self._state == self._HALF_OPEN:
            self._state = self._CLOSED
            self._failure_times.clear()
            logger.info("circuit_breaker_closed", provider=self.name)

    def record_failure(self) -> None:
        now = time.monotonic()
        self._failure_times.append(now)
        self._prune_window()

        if self._state == self._HALF_OPEN:
            # Probe failed — re-open immediately
            self._state = self._OPEN
            self._opened_at = now
            logger.warning("circuit_breaker_reopened", provider=self.name)
            return

        if len(self._failure_times) >= self.failure_threshold:
            self._state = self._OPEN
            self._opened_at = now
            logger.error(
                "circuit_breaker_opened",
                provider=self.name,
                failures=len(self._failure_times),
                window_s=self.window_seconds,
            )


# ── LLM Provider ─────────────────────────────────────────────────────────────

class LLMProvider:
    """Hybrid LLM provider — routes to Ollama (free) or Claude ($) based on config."""

    def __init__(self, settings: Settings, tracer: Any = None) -> None:
        self.settings = settings
        self._total_cost_usd: float = 0.0
        self._tracer = tracer  # LangfuseTracer | None

        # Lazy-import heavy clients so the module loads fast even without keys
        import ollama as _ollama
        self._ollama_client = _ollama.Client(host=settings.ollama_base_url)
        self._claude_client = None
        if settings.is_claude_enabled:
            import anthropic as _anthropic
            self._claude_client = _anthropic.Anthropic(api_key=settings.anthropic_api_key)

        self._ollama_cb = CircuitBreaker("ollama")
        self._claude_cb = CircuitBreaker("claude")

    @property
    def total_cost_usd(self) -> float:
        return self._total_cost_usd

    # ── Public API ────────────────────────────────────────────────────────────

    async def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model_preference: str = "local",
        span_name: str = "llm_generation",
    ) -> LLMResponse:
        """Generate a completion.

        model_preference:
            "local"  — always Ollama (free)
            "cloud"  — Claude if enabled, else Ollama
            "best"   — same as "cloud"
        """
        use_claude = (
            model_preference in ("cloud", "best")
            and self._claude_client is not None
        )

        if use_claude:
            return await self._generate_claude(messages, tools, span_name)
        return await self._generate_ollama(messages, tools, span_name)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts using Ollama nomic-embed-text (always free/local)."""
        embeddings: list[list[float]] = []
        for text_item in texts:
            resp = await asyncio.to_thread(
                self._ollama_client.embed,
                model=self.settings.ollama_embed_model,
                input=text_item,
            )
            embeddings.append(resp["embeddings"][0])
        logger.info(
            "ollama.embed",
            model=self.settings.ollama_embed_model,
            num_texts=len(texts),
        )
        return embeddings

    # ── Ollama backend ────────────────────────────────────────────────────────

    @staticmethod
    def _flatten_content(content: str | list[dict[str, Any]]) -> str:
        """Convert Claude-native content blocks to a plain string for Ollama."""
        if isinstance(content, str):
            return content
        parts: list[str] = []
        for block in content:
            btype = block.get("type", "")
            if btype == "text":
                parts.append(block["text"])
            elif btype == "tool_use":
                import json
                parts.append(f"[Tool call: {block['name']}({json.dumps(block['input'])})]")
            elif btype == "tool_result":
                parts.append(f"[Tool result for {block['tool_use_id']}]: {block['content']}")
        return "\n".join(parts)

    async def _generate_ollama(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        span_name: str = "llm_generation",
    ) -> LLMResponse:
        if not self._ollama_cb.call_allowed():
            raise CircuitBreakerOpen("Ollama circuit breaker is open — rejecting call")

        model = self.settings.ollama_coding_model
        start = time.perf_counter()
        # Flatten any list-format content blocks (produced by _append_tool_interaction)
        # to plain strings that Ollama's chat API can handle.
        flat_messages = [
            {**msg, "content": self._flatten_content(msg["content"])}
            if isinstance(msg.get("content"), list) else msg
            for msg in messages
        ]
        kwargs: dict[str, Any] = {"model": model, "messages": flat_messages}
        if tools:
            kwargs["tools"] = self._convert_tools_to_ollama(tools)

        try:
            raw = await asyncio.to_thread(self._ollama_client.chat, **kwargs)
        except Exception as exc:
            # Some models (e.g. deepseek-coder-v2) don't support tools — retry without them
            if "does not support tools" in str(exc) and "tools" in kwargs:
                logger.warning("ollama.tools_not_supported_retrying", model=model)
                kwargs.pop("tools")
                try:
                    raw = await asyncio.to_thread(self._ollama_client.chat, **kwargs)
                except Exception as exc2:
                    self._ollama_cb.record_failure()
                    logger.error("ollama.generate_error", error=str(exc2))
                    raise
            else:
                self._ollama_cb.record_failure()
                logger.error("ollama.generate_error", error=str(exc))
                raise

        self._ollama_cb.record_success()
        elapsed = time.perf_counter() - start

        content = raw["message"].get("content", "") or ""
        tool_calls: list[ToolCall] = []
        for tc in raw["message"].get("tool_calls", []) or []:
            func = tc.get("function", {})
            tool_calls.append(ToolCall(
                tool_name=func.get("name", ""),
                arguments=func.get("arguments", {}),
            ))

        # Some models (e.g. qwen2.5-coder) output tool calls as JSON text instead
        # of using the native tool-calling API. Parse these so the agent loop works.
        if not tool_calls and content and tools:
            tool_calls = self._extract_text_tool_calls(content, tools) or tool_calls
            if tool_calls:
                content = ""

        usage = {
            "prompt_tokens": raw.get("prompt_eval_count", 0),
            "completion_tokens": raw.get("eval_count", 0),
        }
        logger.info(
            "ollama.generate",
            model=model,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            tool_calls=len(tool_calls),
            elapsed_s=round(elapsed, 3),
        )
        if self._tracer:
            self._tracer.log_generation(span_name, model, messages, content, usage, 0.0, elapsed)
        return LLMResponse(content=content, tool_calls=tool_calls, model=model, usage=usage, cost_usd=0.0)

    @staticmethod
    def _convert_tools_to_ollama(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for tool in tools:
            if "type" in tool and tool["type"] == "function":
                converted.append(tool)
            elif "name" in tool:
                converted.append({
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool.get("parameters", {}),
                    },
                })
            else:
                converted.append(tool)
        return converted

    @staticmethod
    def _extract_text_tool_calls(
        content: str, tools: list[dict[str, Any]]
    ) -> list[ToolCall]:
        """Parse tool calls that the model emitted as raw JSON text.

        Handles two common formats:
          {"name": "...", "arguments": {...}}
          {"tool": "...", "parameters": {...}}
        """
        import json

        known_tools = set()
        for t in tools:
            if t.get("type") == "function":
                known_tools.add(t["function"]["name"])
            elif "name" in t:
                known_tools.add(t["name"])

        calls: list[ToolCall] = []
        # Scan every '{' position and try to decode a JSON object from there.
        # raw_decode returns an *absolute* end index into the original string.
        decoder = json.JSONDecoder()
        idx = 0
        while idx < len(content):
            start = content.find("{", idx)
            if start == -1:
                break
            try:
                obj, abs_end = decoder.raw_decode(content, start)
                if isinstance(obj, dict):
                    name = obj.get("name") or obj.get("tool", "")
                    args = (
                        obj.get("arguments")
                        or obj.get("parameters")
                        or obj.get("input")
                        or {}
                    )
                    if name and name in known_tools and isinstance(args, dict):
                        calls.append(ToolCall(tool_name=name, arguments=args))
                idx = abs_end
            except (json.JSONDecodeError, ValueError):
                idx = start + 1
        return calls

    # ── Claude backend ────────────────────────────────────────────────────────

    async def _generate_claude(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        span_name: str = "llm_generation",
    ) -> LLMResponse:
        assert self._claude_client is not None

        if not self._claude_cb.call_allowed():
            raise CircuitBreakerOpen("Claude circuit breaker is open — falling back to Ollama")

        model = self.settings.claude_model
        start = time.perf_counter()

        system_text: str | None = None
        api_messages: list[dict[str, Any]] = []
        for msg in messages:
            if msg["role"] == "system":
                system_text = msg["content"]
            else:
                api_messages.append({"role": msg["role"], "content": msg["content"]})

        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": 4096,
            "messages": api_messages,
        }

        # Prompt caching: mark system prompt as ephemeral so repeated calls
        # within 5 min reuse the cached version (~90% cheaper on input tokens).
        if system_text:
            kwargs["system"] = [
                {"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}
            ]

        if tools:
            claude_tools = self._convert_tools_to_claude(tools)
            # Cache the tool list too — it's static per agent and large
            if claude_tools:
                claude_tools[-1]["cache_control"] = {"type": "ephemeral"}
            kwargs["tools"] = claude_tools

        try:
            raw = await asyncio.to_thread(self._claude_client.messages.create, **kwargs)
        except Exception as exc:
            self._claude_cb.record_failure()
            logger.error("claude.generate_error", error=str(exc))
            # Fall back to Ollama on Claude failure
            logger.warning("claude.fallback_to_ollama")
            return await self._generate_ollama(messages, tools)

        self._claude_cb.record_success()
        elapsed = time.perf_counter() - start

        content_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in raw.content:
            if block.type == "text":
                content_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(tool_name=block.name, arguments=block.input))

        content = "\n".join(content_parts)
        input_tokens = raw.usage.input_tokens
        output_tokens = raw.usage.output_tokens
        cache_creation = getattr(raw.usage, "cache_creation_input_tokens", 0) or 0
        cache_read = getattr(raw.usage, "cache_read_input_tokens", 0) or 0

        cost = (
            (input_tokens - cache_creation - cache_read) * _CLAUDE_INPUT_COST_PER_M / 1_000_000
            + output_tokens * _CLAUDE_OUTPUT_COST_PER_M / 1_000_000
            + cache_creation * _CLAUDE_CACHE_WRITE_COST_PER_M / 1_000_000
            + cache_read * _CLAUDE_CACHE_READ_COST_PER_M / 1_000_000
        )
        self._total_cost_usd += cost

        usage = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_creation_tokens": cache_creation,
            "cache_read_tokens": cache_read,
        }
        logger.info(
            "claude.generate",
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read=cache_read,
            cache_creation=cache_creation,
            tool_calls=len(tool_calls),
            cost_usd=round(cost, 6),
            total_cost_usd=round(self._total_cost_usd, 6),
            elapsed_s=round(elapsed, 3),
        )
        if self._tracer:
            self._tracer.log_generation(span_name, model, messages, content, usage, cost, elapsed)
        return LLMResponse(content=content, tool_calls=tool_calls, model=model, usage=usage, cost_usd=cost)

    @staticmethod
    def _convert_tools_to_claude(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for tool in tools:
            if "input_schema" in tool:
                converted.append(tool)
            elif "type" in tool and tool["type"] == "function":
                func = tool["function"]
                converted.append({
                    "name": func["name"],
                    "description": func.get("description", ""),
                    "input_schema": func.get("parameters", {"type": "object", "properties": {}}),
                })
            elif "name" in tool:
                converted.append({
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "input_schema": tool.get("parameters", {"type": "object", "properties": {}}),
                })
            else:
                converted.append(tool)
        return converted
