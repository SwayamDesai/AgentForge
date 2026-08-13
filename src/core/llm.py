"""Model gateway for local Ollama and optional Groq/Claude providers.

Patterns implemented
--------------------
Circuit Breaker  — after 5 failures in 60 s the circuit opens; single test call
                   after a 30 s cooldown (half-open); closes on success.
Retry backoff    — honours ``Retry-After`` when present, otherwise exponential,
                   and always adds jitter so limited callers do not retry in
                   synchronized waves.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from collections import deque
from typing import Any
from uuid import uuid4

import structlog
from pydantic import BaseModel, ValidationError

from src.cache.inference import ExactInferenceCache
from src.core.rate_limiter import ProviderRateLimiter, RateLimitUnsatisfiable
from src.core.config import Settings
from src.core.model_routing import (
    GenerationOutcome,
    GenerationRequest,
    ModelRole,
    ModelRouter,
    ProviderName,
    RouteCandidate,
    TokenBudgetExceeded,
    TokenLedger,
)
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
        self._probe_in_flight = False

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
                self._probe_in_flight = True
                logger.info("circuit_breaker_half_open", provider=self.name)
                return True
            return False
        # HALF_OPEN — only one probe at a time
        if self._probe_in_flight:
            return False
        self._probe_in_flight = True
        return True

    def record_success(self) -> None:
        if self._state == self._HALF_OPEN:
            self._state = self._CLOSED
            self._probe_in_flight = False
            self._failure_times.clear()
            logger.info("circuit_breaker_closed", provider=self.name)

    def record_failure(self) -> None:
        now = time.monotonic()
        self._failure_times.append(now)
        self._prune_window()

        if self._state == self._HALF_OPEN:
            # Probe failed — re-open immediately
            self._state = self._OPEN
            self._probe_in_flight = False
            self._opened_at = now
            logger.warning("circuit_breaker_reopened", provider=self.name)
            return

        if len(self._failure_times) >= self.failure_threshold:
            self._state = self._OPEN
            self._probe_in_flight = False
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
        self._groq_client = None
        self._groq_secondary_client = None
        if settings.is_groq_enabled:
            from groq import AsyncGroq
            # Central gateway owns Retry-After, retry budgets, fallback and
            # telemetry; disable the SDK's hidden retry/sleep loop.
            self._groq_client = AsyncGroq(api_key=settings.groq_api_key, max_retries=0)
            if settings.is_groq_secondary_enabled:
                self._groq_secondary_client = AsyncGroq(
                    api_key=settings.groq_secondary_api_key, max_retries=0
                )
        # NIM speaks the OpenAI wire format, so it needs no SDK of its own. The
        # client is created lazily inside the running loop and closed by aclose().
        self._nvidia_client: Any = None
        self._claude_client = None
        if settings.is_claude_enabled:
            import anthropic as _anthropic
            self._claude_client = _anthropic.Anthropic(api_key=settings.anthropic_api_key)

        self._ollama_cb = CircuitBreaker("ollama")
        self._groq_cb = CircuitBreaker("groq")
        # Independent breaker: one exhausted organization must not disable the
        # other, which is the entire point of having a second pool.
        self._groq_secondary_cb = CircuitBreaker("groq_secondary")
        self._nvidia_cb = CircuitBreaker("nvidia")
        self._claude_cb = CircuitBreaker("claude")
        self._rate_limiters = _build_rate_limiters(settings)
        self.router = ModelRouter(settings)
        self.token_ledger = TokenLedger(settings.llm_task_token_budget)
        self.exact_cache = ExactInferenceCache(
            settings.inference_exact_cache_ttl_seconds,
            settings.inference_exact_cache_max_entries,
        )
        self.semantic_cache: Any = None
        self._metrics: dict[str, int] = {
            "provider_calls": 0,
            "fallbacks": 0,
            "transient_retries": 0,
            "exact_cache_hits": 0,
            "exact_cache_misses": 0,
            "semantic_cache_hits": 0,
            "semantic_cache_misses": 0,
            "estimated_prompt_tokens_saved": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "embedding_texts": 0,
            "embedding_unique_texts": 0,
            "embedding_batches": 0,
            "rate_limit_retries": 0,
            "rate_limit_exhaustions": 0,
            "rate_limit_pool_switches": 0,
            "rate_limit_paced_calls": 0,
            "rate_limit_paced_ms": 0,
        }
        self._task_metrics: dict[str, dict[str, int]] = {}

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
        *,
        role: ModelRole | str | None = None,
        task_id: str | None = None,
        response_model: type[BaseModel] | None = None,
        repository_id: str | None = None,
        revision: str | None = None,
        allow_cache: bool = True,
        _structured_retry: bool = True,
    ) -> LLMResponse:
        """Route a bounded call; legacy preference is accepted but not authoritative."""
        selected_role = _coerce_role(role, span_name, model_preference)
        route = self.router.route(selected_role)
        estimated_input = _estimate_tokens(messages, tools)
        reservation_input = _token_upper_bound(messages, tools)
        if estimated_input > self.settings.llm_call_input_token_limit:
            raise TokenBudgetExceeded(
                f"Call input exceeds {self.settings.llm_call_input_token_limit} tokens"
            )
        task_key = task_id or f"anonymous:{uuid4()}"
        schema = response_model.model_json_schema() if response_model else None

        if (
            allow_cache and route.exact_cache_allowed and not tools
            and repository_id and revision
        ):
            for candidate in route.candidates:
                key = self.exact_cache.key(
                    provider=candidate.provider.value,
                    model=candidate.model,
                    role=selected_role,
                    prompt_version=self.settings.inference_prompt_version,
                    messages=messages,
                    tools=tools,
                    response_schema=schema,
                    repository_id=repository_id,
                    revision=revision,
                )
                cached = self.exact_cache.get(selected_role, key)
                if cached is None:
                    continue
                if response_model and not _structured_valid(cached.content, response_model):
                    continue
                self._bump("exact_cache_hits", task_key)
                self._bump("estimated_prompt_tokens_saved", task_key, estimated_input)
                return cached.model_copy(
                    update={
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                        "cost_usd": 0.0,
                        "metadata": {
                            **cached.metadata,
                            "cache": "exact_hit",
                            "estimated_prompt_tokens_saved": estimated_input,
                            "role": selected_role.value,
                        }
                    }
                )
            self._bump("exact_cache_misses", task_key)

        semantic_query = json.dumps(messages, sort_keys=True, default=str)
        if (
            allow_cache
            and route.semantic_cache_allowed
            and not tools
            and self.semantic_cache is not None
        ):
            for candidate in route.candidates:
                cached = await self.semantic_cache.get(
                    role=selected_role,
                    model=candidate.model,
                    prompt_version=self.settings.inference_prompt_version,
                    query=semantic_query,
                    repository_id=repository_id,
                    revision=revision,
                )
                if cached is None:
                    continue
                if response_model and not _structured_valid(cached.content, response_model):
                    continue
                self._bump("semantic_cache_hits", task_key)
                self._bump("estimated_prompt_tokens_saved", task_key, estimated_input)
                return cached.model_copy(
                    update={
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                        "cost_usd": 0.0,
                        "metadata": {
                            **cached.metadata,
                            "cache": "semantic_hit",
                            "estimated_prompt_tokens_saved": estimated_input,
                            "role": selected_role.value,
                        }
                    }
                )
            self._bump("semantic_cache_misses", task_key)

        response, candidate, fallback_count, retry_count = await self._execute_route(
            route.candidates, messages, tools, span_name, route.max_output_tokens,
            route.max_attempts_per_provider, task_key, estimated_input,
            route.exact_cache_allowed, reservation_input,
        )

        if response_model and not _structured_valid(response.content, response_model):
            if not _structured_retry:
                raise ValueError("Model response failed the required structured schema")
            correction = [
                *messages,
                {
                    "role": "user",
                    "content": (
                        "Your previous response was invalid. Return only JSON matching this schema:\n"
                        + json.dumps(schema, sort_keys=True)
                    ),
                },
            ]
            response = await self.generate(
                correction,
                tools=None,
                model_preference=model_preference,
                span_name=span_name,
                role=selected_role,
                task_id=task_key,
                response_model=response_model,
                repository_id=repository_id,
                revision=revision,
                allow_cache=False,
                _structured_retry=False,
            )
            provider_value = response.metadata.get("provider")
            if provider_value:
                candidate = RouteCandidate(
                    provider=ProviderName(provider_value), model=response.model
                )
                fallback_count = int(response.metadata.get("fallback_count", 0))
                retry_count += int(response.metadata.get("retry_count", 0))
        response = response.model_copy(
            update={
                "metadata": {
                    **response.metadata,
                    "role": selected_role.value,
                    "provider": candidate.provider.value,
                    "fallback_count": fallback_count,
                    "retry_count": retry_count,
                    "cache": "miss",
                }
            }
        )
        if (
            allow_cache
            and route.exact_cache_allowed
            and not tools
            and repository_id
            and revision
            and (response_model is None or _structured_valid(response.content, response_model))
        ):
            key = self.exact_cache.key(
                provider=candidate.provider.value,
                model=candidate.model,
                role=selected_role,
                prompt_version=self.settings.inference_prompt_version,
                messages=messages,
                tools=tools,
                response_schema=schema,
                repository_id=repository_id,
                revision=revision,
            )
            self.exact_cache.set(selected_role, key, response)
        if (
            allow_cache
            and route.semantic_cache_allowed
            and not tools
            and self.semantic_cache is not None
        ):
            await self.semantic_cache.set(
                role=selected_role,
                model=response.model,
                prompt_version=self.settings.inference_prompt_version,
                query=semantic_query,
                response=response,
                repository_id=repository_id,
                revision=revision,
            )
        return response

    async def _execute_route(
        self,
        candidates: list[RouteCandidate],
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        span_name: str,
        max_output_tokens: int,
        max_attempts: int,
        task_key: str,
        estimated_input: int,
        deterministic: bool,
        reservation_input: int,
    ) -> tuple[LLMResponse, RouteCandidate, int, int]:
        retries = 0
        last_error: Exception | None = None
        for candidate_index, candidate in enumerate(candidates):
            if candidate_index:
                self._bump("fallbacks", task_key)
            breaker = self._breaker_for(candidate.provider)
            if breaker is not None and not breaker.call_allowed():
                # Checked before pacing: sleeping for a pool that will refuse in
                # 0 ms is pure latency, and the allowance would be spent for
                # nothing.
                last_error = CircuitBreakerOpen(
                    f"{candidate.provider.value} circuit breaker is open"
                )
                continue
            for attempt in range(max_attempts):
                try:
                    paced_cost = estimated_input + min(
                        max_output_tokens,
                        self.settings.provider_rate_limit_output_estimate,
                    )
                    await self._pace(candidate, paced_cost, task_key)
                except RateLimitUnsatisfiable as exc:
                    # This pool cannot serve the call in time; try the next one
                    # rather than sleeping against a limit that will not clear.
                    last_error = exc
                    logger.warning(
                        "rate_limit_pool_skipped",
                        pool=candidate.provider.value,
                        reason=str(exc),
                    )
                    break
                reservation = await self.token_ledger.reserve(
                    task_key, reservation_input, max_output_tokens
                )
                try:
                    self._bump("provider_calls", task_key)
                    response = await self._call_candidate(
                        candidate,
                        messages,
                        tools,
                        span_name,
                        max_output_tokens,
                        deterministic,
                    )
                    input_tokens, output_tokens = _usage_tokens(response.usage)
                    # Providers sometimes omit usage. Conservative accounting
                    # prevents a zero-telemetry budget bypass.
                    input_tokens = input_tokens or estimated_input
                    output_tokens = output_tokens or _estimate_tokens(
                        [{"role": "assistant", "content": response.content}], None
                    )
                    await self.token_ledger.settle(reservation, input_tokens, output_tokens)
                    self._bump("input_tokens", task_key, input_tokens)
                    self._bump("output_tokens", task_key, output_tokens)
                    self._bump(
                        "cost_micro_usd", task_key,
                        int(round(response.cost_usd * 1_000_000)),
                    )
                    return response, candidate, candidate_index, retries
                except Exception as exc:
                    if not _is_rate_limit_error(exc):
                        # Nothing was metered at the provider, so holding the
                        # pacing debit would throttle the recovery attempts.
                        await self._refund_pace(candidate, paced_cost)
                    # A failed network/provider attempt can still consume input
                    # tokens; charge the conservative prompt estimate.
                    await self.token_ledger.settle(reservation, estimated_input, 0)
                    last_error = exc
                    kind, retry_after = _provider_error(exc)
                    if kind == "permanent":
                        raise
                    if kind != "transient":
                        raise
                    if (
                        _is_rate_limit_error(exc)
                        or isinstance(exc, CircuitBreakerOpen)
                    ) and candidate_index + 1 < len(candidates):
                        # A rate limit or an open breaker means this pool has
                        # nothing to give right now.  Another pool is strictly
                        # better than sleeping on one that will refuse instantly.
                        self._bump("rate_limit_pool_switches", task_key)
                        break
                    if attempt + 1 < max_attempts:
                        retries += 1
                        self._bump("transient_retries", task_key)
                        if _is_rate_limit_error(exc):
                            self._bump("rate_limit_retries", task_key)
                        base_delay = (
                            retry_after
                            if retry_after is not None
                            else self.settings.llm_retry_base_delay_seconds * (2**attempt)
                        )
                        await asyncio.sleep(_jittered_delay(base_delay))
                        continue
                    break
        if last_error:
            if _is_rate_limit_error(last_error):
                self._bump("rate_limit_exhaustions", task_key)
            raise last_error
        raise RuntimeError("No configured model route is available")

    async def _call_candidate(
        self,
        candidate: RouteCandidate,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        span_name: str,
        max_output_tokens: int,
        deterministic: bool = False,
    ) -> LLMResponse:
        if candidate.provider in {ProviderName.GROQ, ProviderName.GROQ_SECONDARY}:
            return await self._generate_groq(
                messages, tools, span_name, candidate.model, max_output_tokens, deterministic,
                secondary=candidate.provider == ProviderName.GROQ_SECONDARY,
            )
        if candidate.provider == ProviderName.NVIDIA:
            return await self._generate_nvidia(
                messages, tools, span_name, candidate.model, max_output_tokens, deterministic
            )
        if candidate.provider == ProviderName.CLAUDE:
            return await self._generate_claude(
                messages, tools, span_name, candidate.model, max_output_tokens, deterministic
            )
        return await self._generate_ollama(
            messages, tools, span_name, candidate.model, max_output_tokens, deterministic
        )

    async def generate_batch(
        self, requests: list[GenerationRequest]
    ) -> list[GenerationOutcome]:
        """Run only caller-declared independent requests with bounded concurrency."""
        semaphore = asyncio.Semaphore(self.settings.llm_batch_max_concurrency)

        async def one(index: int, request: GenerationRequest) -> GenerationOutcome:
            async with semaphore:
                try:
                    response = await self.generate(
                        request.messages,
                        request.tools,
                        span_name=request.span_name,
                        role=request.role,
                        task_id=request.task_id,
                        repository_id=request.repository_id,
                        revision=request.revision,
                    )
                    return GenerationOutcome(index=index, success=True, response=response)
                except Exception as exc:
                    return GenerationOutcome(
                        index=index, success=False, error_type=type(exc).__name__
                    )

        return await asyncio.gather(
            *(one(index, request) for index, request in enumerate(requests))
        )

    async def _pace(
        self, candidate: RouteCandidate, cost: int, task_key: str
    ) -> None:
        """Wait for this pool's allowance before spending a call on it."""
        limiter = self._rate_limiters.get(candidate.provider)
        if limiter is None or not limiter.enabled:
            return
        waited = await limiter.acquire(cost)
        if waited > 0:
            self._bump("rate_limit_paced_calls", task_key)
            self._bump("rate_limit_paced_ms", task_key, int(waited * 1000))

    def _breaker_for(self, provider: ProviderName) -> CircuitBreaker | None:
        return {
            ProviderName.GROQ: self._groq_cb,
            ProviderName.GROQ_SECONDARY: self._groq_secondary_cb,
            ProviderName.NVIDIA: self._nvidia_cb,
            ProviderName.CLAUDE: self._claude_cb,
            ProviderName.OLLAMA: self._ollama_cb,
        }.get(provider)

    async def _refund_pace(self, candidate: RouteCandidate, cost: int) -> None:
        limiter = self._rate_limiters.get(candidate.provider)
        if limiter is not None and limiter.enabled:
            await limiter.refund(cost)

    def rate_limiter_snapshot(self) -> dict[str, dict[str, float]]:
        return {
            provider.value: limiter.snapshot()
            for provider, limiter in self._rate_limiters.items()
            if limiter.enabled
        }

    def metrics_snapshot(self) -> dict[str, int]:
        return dict(self._metrics)

    def finish_task_metrics(self, task_id: str) -> dict[str, int]:
        """Atomically detach process-local counters for one completed task."""
        return dict(self._task_metrics.pop(task_id, {}))

    def task_metrics_snapshot(self, task_id: str) -> dict[str, int]:
        """Read in-flight task counters without detaching them."""
        metrics = dict(self._task_metrics.get(task_id, {}))
        usage = self.token_ledger.snapshot(task_id)
        metrics.update(usage.model_dump())
        return metrics

    def _bump(self, metric: str, task_id: str | None = None, amount: int = 1) -> None:
        self._metrics[metric] = self._metrics.get(metric, 0) + amount
        if task_id:
            counters = self._task_metrics.setdefault(task_id, {})
            counters[metric] = counters.get(metric, 0) + amount

    def attach_semantic_cache(self, cache: Any) -> None:
        self.semantic_cache = cache

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed bounded batches, de-duplicating identical inputs while preserving order."""
        if not texts:
            return []
        unique = list(dict.fromkeys(texts))
        by_text: dict[str, list[float]] = {}
        self._metrics["embedding_texts"] += len(texts)
        self._metrics["embedding_unique_texts"] += len(unique)
        for start in range(0, len(unique), self.settings.embedding_batch_size):
            batch = unique[start : start + self.settings.embedding_batch_size]
            self._metrics["embedding_batches"] += 1
            resp = await asyncio.to_thread(
                self._ollama_client.embed,
                model=self.settings.ollama_embed_model,
                input=batch,
            )
            batch_embeddings = resp["embeddings"]
            if len(batch_embeddings) != len(batch):
                raise ValueError("Embedding provider returned incorrect batch cardinality")
            by_text.update(zip(batch, batch_embeddings, strict=True))
        logger.info(
            "ollama.embed",
            model=self.settings.ollama_embed_model,
            num_texts=len(texts),
        )
        return [by_text[text] for text in texts]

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
        model: str | None = None,
        max_output_tokens: int | None = None,
        deterministic: bool = False,
    ) -> LLMResponse:
        if not self._ollama_cb.call_allowed():
            raise CircuitBreakerOpen("Ollama circuit breaker is open — rejecting call")

        model = model or self.settings.ollama_coding_model
        start = time.perf_counter()
        # Flatten any list-format content blocks (produced by _append_tool_interaction)
        # to plain strings that Ollama's chat API can handle.
        flat_messages = [
            {**msg, "content": self._flatten_content(msg["content"])}
            if isinstance(msg.get("content"), list) else msg
            for msg in messages
        ]
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": flat_messages,
            "options": {
                "num_predict": max_output_tokens or self.settings.llm_large_output_token_limit,
                "temperature": 0.0 if deterministic else 0.2,
            },
        }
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
                    if _provider_error(exc2)[0] == "transient":
                        self._ollama_cb.record_failure()
                    logger.error("ollama.generate_error", error_type=type(exc2).__name__)
                    raise
            else:
                if _provider_error(exc)[0] == "transient":
                    self._ollama_cb.record_failure()
                logger.error("ollama.generate_error", error_type=type(exc).__name__)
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
        # Qwen-family models may use the human-readable form produced in our
        # cross-provider conversation history. Parse only the exact wrapper and
        # only allow tools present in the current capability schema.
        wrapper = re.compile(r"\[Tool call:\s*([A-Za-z_][A-Za-z0-9_.-]*)\(")
        stripped = content.strip()
        position = 0
        wrapped_calls: list[ToolCall] = []
        while position < len(stripped):
            match = wrapper.match(stripped, position)
            if not match or match.group(1) not in known_tools:
                wrapped_calls = []
                break
            try:
                arguments, end = json.JSONDecoder().raw_decode(stripped, match.end())
            except (json.JSONDecodeError, ValueError):
                wrapped_calls = []
                break
            closing = end
            while closing < len(stripped) and stripped[closing].isspace():
                closing += 1
            if not isinstance(arguments, dict) or stripped[closing:closing + 2] != ")]":
                wrapped_calls = []
                break
            wrapped_calls.append(
                ToolCall(tool_name=match.group(1), arguments=arguments)
            )
            position = closing + 2
            while position < len(stripped) and stripped[position].isspace():
                position += 1
        if wrapped_calls and position == len(stripped):
            calls.extend(wrapped_calls)
        if calls:
            return calls

        # Some local Qwen builds emit normal prose followed by one explicit
        # terminal tool payload. The marker must be a unique heading and the
        # complete remainder must be valid JSON containing only known tools.
        tool_sections = list(re.finditer(r"(?m)^# Tools\s*$", stripped))
        if len(tool_sections) == 1:
            payload = stripped[tool_sections[0].end():].strip()
            try:
                decoded_section = json.loads(payload)
            except (json.JSONDecodeError, ValueError):
                return []
            section_objects = (
                decoded_section if isinstance(decoded_section, list)
                else [decoded_section]
            )
            for obj in section_objects:
                if not isinstance(obj, dict):
                    return []
                name = obj.get("name") or obj.get("tool", "")
                args = (
                    obj.get("arguments")
                    or obj.get("parameters")
                    or obj.get("input")
                    or {}
                )
                if name not in known_tools or not isinstance(args, dict):
                    return []
                calls.append(ToolCall(tool_name=name, arguments=args))
            return calls

        # Legacy JSON tool calls are also accepted only when the entire model
        # response is JSON (optionally in one JSON code fence). This avoids
        # treating examples or injected prose as executable instructions.
        json_text = stripped
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, re.DOTALL)
        if fenced:
            json_text = fenced.group(1)
        try:
            decoded = json.loads(json_text)
        except (json.JSONDecodeError, ValueError):
            decoded = None
        objects = decoded if isinstance(decoded, list) else [decoded]
        for obj in objects:
            if not isinstance(obj, dict):
                continue
            name = obj.get("name") or obj.get("tool", "")
            args = (
                obj.get("arguments")
                or obj.get("parameters")
                or obj.get("input")
                or {}
            )
            if name and name in known_tools and isinstance(args, dict):
                calls.append(ToolCall(tool_name=name, arguments=args))
        return calls

    # ── Groq backend ─────────────────────────────────────────────────────────

    @staticmethod
    def _convert_messages_to_openai(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Convert internal/Claude tool blocks to OpenAI-compatible messages."""
        converted: list[dict[str, Any]] = []
        for message in messages:
            role = message["role"]
            content = message.get("content", "")
            if isinstance(content, str):
                converted.append({"role": role, "content": content})
                continue

            if role == "assistant":
                text_parts: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                for block in content:
                    if block.get("type") == "text":
                        text_parts.append(block.get("text", ""))
                    elif block.get("type") == "tool_use":
                        import json
                        tool_calls.append({
                            "id": block["id"],
                            "type": "function",
                            "function": {
                                "name": block["name"],
                                "arguments": json.dumps(block.get("input", {})),
                            },
                        })
                assistant_message: dict[str, Any] = {
                    "role": "assistant",
                    "content": "\n".join(text_parts) or None,
                }
                if tool_calls:
                    assistant_message["tool_calls"] = tool_calls
                converted.append(assistant_message)
                continue

            # OpenAI-compatible APIs require one role=tool message per result.
            for block in content:
                if block.get("type") == "tool_result":
                    converted.append({
                        "role": "tool",
                        "tool_call_id": block["tool_use_id"],
                        "content": str(block.get("content", "")),
                    })
                elif block.get("type") == "text":
                    converted.append({"role": role, "content": block.get("text", "")})
        return converted

    async def _generate_groq(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        span_name: str = "llm_generation",
        model: str | None = None,
        max_output_tokens: int | None = None,
        deterministic: bool = False,
        secondary: bool = False,
    ) -> LLMResponse:
        """Generate with Groq's OpenAI-compatible chat API.

        ``secondary`` selects the second organization's credential and its own
        circuit breaker; everything else about the call is identical.
        """
        client = self._groq_secondary_client if secondary else self._groq_client
        breaker = self._groq_secondary_cb if secondary else self._groq_cb
        pool = "groq_secondary" if secondary else "groq"
        assert client is not None

        if not breaker.call_allowed():
            raise CircuitBreakerOpen(f"{pool} circuit breaker is open")

        model = model or self.settings.groq_model
        api_messages = self._convert_messages_to_openai(messages)
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": api_messages,
            "max_completion_tokens": max_output_tokens or self.settings.llm_large_output_token_limit,
            "temperature": 0.0 if deterministic else 0.2,
        }
        if tools:
            kwargs["tools"] = self._convert_tools_to_ollama(tools)
        if model.startswith("qwen/"):
            # Groq's Qwen endpoint otherwise spends much of the free-tier TPM
            # budget on hidden/visible chain-of-thought. Agent tool selection
            # and schema-constrained lifecycle calls need concise final output.
            kwargs["reasoning_effort"] = "none"
            kwargs["reasoning_format"] = "hidden"

        start = time.perf_counter()
        try:
            raw = await client.chat.completions.create(**kwargs)
        except Exception as exc:
            if _provider_error(exc)[0] == "transient":
                breaker.record_failure()
            logger.error(
                "groq.generate_error",
                pool=pool,
                model=model,
                error_type=type(exc).__name__,
            )
            raise

        breaker.record_success()
        elapsed = time.perf_counter() - start
        message = raw.choices[0].message
        content = message.content or ""
        tool_calls: list[ToolCall] = []
        for tool_call in message.tool_calls or []:
            import json
            arguments = tool_call.function.arguments
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
            tool_calls.append(ToolCall(
                tool_name=tool_call.function.name,
                arguments=arguments,
            ))

        if not tool_calls and content and tools:
            tool_calls = self._extract_text_tool_calls(content, tools)
            if tool_calls:
                content = ""

        usage_obj = getattr(raw, "usage", None)
        usage = {
            "prompt_tokens": getattr(usage_obj, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage_obj, "completion_tokens", 0) or 0,
        }
        logger.info(
            "groq.generate",
            pool=pool,
            model=model,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            tool_calls=len(tool_calls),
            elapsed_s=round(elapsed, 3),
        )
        if self._tracer:
            self._tracer.log_generation(
                span_name, model, messages, content, usage, 0.0, elapsed
            )
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            model=model,
            usage=usage,
            cost_usd=0.0,
        )

    # ── NVIDIA NIM backend ───────────────────────────────────────────────────

    def _ensure_nvidia_client(self) -> Any:
        if self._nvidia_client is None:
            import httpx

            self._nvidia_client = httpx.AsyncClient(
                base_url=self.settings.nvidia_base_url.rstrip("/"),
                headers={
                    "Authorization": f"Bearer {self.settings.nvidia_api_key}",
                    "Accept": "application/json",
                },
                timeout=self.settings.nvidia_timeout_seconds,
            )
        return self._nvidia_client

    async def aclose(self) -> None:
        """Release provider connections owned by this gateway."""
        if self._nvidia_client is not None:
            await self._nvidia_client.aclose()
            self._nvidia_client = None

    async def _generate_nvidia(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        span_name: str = "llm_generation",
        model: str | None = None,
        max_output_tokens: int | None = None,
        deterministic: bool = False,
    ) -> LLMResponse:
        """Generate through NVIDIA NIM's OpenAI-compatible chat completions API."""
        if not self._nvidia_cb.call_allowed():
            raise CircuitBreakerOpen("NVIDIA circuit breaker is open")

        model = model or self.settings.nvidia_model
        payload: dict[str, Any] = {
            "model": model,
            "messages": self._convert_messages_to_openai(messages),
            "max_tokens": max_output_tokens or self.settings.llm_large_output_token_limit,
            "temperature": 0.0 if deterministic else 0.2,
            "stream": False,
        }
        if tools:
            payload["tools"] = self._convert_tools_to_ollama(tools)

        client = self._ensure_nvidia_client()
        start = time.perf_counter()
        try:
            response = await client.post("/chat/completions", json=payload)
            # HTTPStatusError carries .response, so the shared classifier reads
            # its status code and Retry-After exactly as it does for the SDKs.
            response.raise_for_status()
            raw = response.json()
        except Exception as exc:
            if _provider_error(exc)[0] == "transient":
                self._nvidia_cb.record_failure()
            # Status and a short body excerpt: an HTTPStatusError alone does not
            # say whether the pool is rate limited, out of credit, or misrouted.
            response_obj = getattr(exc, "response", None)
            logger.error(
                "nvidia.generate_error",
                model=model,
                error_type=type(exc).__name__,
                status_code=getattr(response_obj, "status_code", None),
                detail=(getattr(response_obj, "text", "") or "")[:200],
            )
            raise

        self._nvidia_cb.record_success()
        elapsed = time.perf_counter() - start
        choices = raw.get("choices") or [{}]
        message = choices[0].get("message") or {}
        content = message.get("content") or ""
        tool_calls: list[ToolCall] = []
        for tool_call in message.get("tool_calls") or []:
            function = tool_call.get("function", {})
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
            if isinstance(arguments, dict):
                tool_calls.append(
                    ToolCall(tool_name=function.get("name", ""), arguments=arguments)
                )

        if not tool_calls and content and tools:
            tool_calls = self._extract_text_tool_calls(content, tools)
            if tool_calls:
                content = ""

        usage_raw = raw.get("usage") or {}
        usage = {
            "prompt_tokens": int(usage_raw.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(usage_raw.get("completion_tokens", 0) or 0),
        }
        logger.info(
            "nvidia.generate",
            model=model,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            tool_calls=len(tool_calls),
            elapsed_s=round(elapsed, 3),
        )
        if self._tracer:
            self._tracer.log_generation(
                span_name, model, messages, content, usage, 0.0, elapsed
            )
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            model=model,
            usage=usage,
            cost_usd=0.0,
        )

    # ── Claude backend ────────────────────────────────────────────────────────

    async def _generate_claude(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        span_name: str = "llm_generation",
        model: str | None = None,
        max_output_tokens: int | None = None,
        deterministic: bool = False,
    ) -> LLMResponse:
        assert self._claude_client is not None

        if not self._claude_cb.call_allowed():
            raise CircuitBreakerOpen("Claude circuit breaker is open — falling back to Ollama")

        model = model or self.settings.claude_model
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
            "max_tokens": max_output_tokens or self.settings.llm_large_output_token_limit,
            "messages": api_messages,
            "temperature": 0.0 if deterministic else 0.2,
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
            if _provider_error(exc)[0] == "transient":
                self._claude_cb.record_failure()
            logger.error("claude.generate_error", error_type=type(exc).__name__)
            raise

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


def _build_rate_limiters(
    settings: Settings,
) -> dict[ProviderName, ProviderRateLimiter]:
    """One limiter per pool: separate credentials mean separate allowances."""
    configured = {
        ProviderName.GROQ: (
            settings.groq_tokens_per_minute,
            settings.groq_requests_per_minute,
        ),
        ProviderName.GROQ_SECONDARY: (
            settings.groq_secondary_tokens_per_minute,
            settings.groq_secondary_requests_per_minute,
        ),
        ProviderName.NVIDIA: (
            settings.nvidia_tokens_per_minute,
            settings.nvidia_requests_per_minute,
        ),
    }
    if not settings.provider_rate_limit_enabled:
        return {}
    return {
        provider: ProviderRateLimiter(
            provider.value,
            tokens_per_minute=tokens,
            requests_per_minute=requests,
            max_wait_seconds=settings.provider_rate_limit_max_wait_seconds,
        )
        for provider, (tokens, requests) in configured.items()
    }


def _coerce_role(
    role: ModelRole | str | None, span_name: str, model_preference: str
) -> ModelRole:
    if role is not None:
        try:
            return role if isinstance(role, ModelRole) else ModelRole(role)
        except ValueError:
            return ModelRole.GENERAL
    mapping = {
        "planning": ModelRole.PLANNING,
        "coding": ModelRole.CODING,
        "review": ModelRole.REVIEW,
        "security": ModelRole.SECURITY,
        "summarization": ModelRole.SUMMARIZATION,
    }
    return mapping.get(span_name, ModelRole.GENERAL)


def _estimate_tokens(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
) -> int:
    serialized = json.dumps(
        {"messages": messages, "tools": tools or []}, default=str, separators=(",", ":")
    )
    return max(1, (len(serialized) + 3) // 4)


def _token_upper_bound(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
) -> int:
    """Tokenizer-independent upper bound based on canonical UTF-8 bytes."""
    serialized = json.dumps(
        {"messages": messages, "tools": tools or []},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return max(1, len(serialized.encode("utf-8")))


_RETRY_JITTER_RATIO = 0.3


def _jittered_delay(base_delay: float) -> float:
    """Spread retries so limited callers do not retry in synchronized waves.

    Jitter is applied to a server-supplied ``Retry-After`` as well, because every
    rate-limited caller receives the same value and would otherwise return at the
    same instant and re-trigger the limit.
    """
    bounded = max(0.0, float(base_delay))
    if bounded == 0.0:
        return 0.0
    return bounded + random.uniform(0.0, bounded * _RETRY_JITTER_RATIO)


def _usage_tokens(usage: dict[str, Any]) -> tuple[int, int]:
    input_tokens = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
    output_tokens = int(
        usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
    )
    return input_tokens, output_tokens


def _structured_valid(content: str, response_model: type[BaseModel]) -> bool:
    try:
        response_model.model_validate_json(content)
        return True
    except (ValidationError, ValueError):
        return False


def _provider_error(exc: Exception) -> tuple[str, float | None]:
    status = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None)
    retry_after: float | None = None
    headers = getattr(response, "headers", None) or getattr(exc, "headers", None)
    if headers:
        try:
            retry_after = min(30.0, max(0.0, float(headers.get("retry-after"))))
        except (TypeError, ValueError):
            retry_after = None
    if status in {400, 401, 403, 404, 422}:
        return "permanent", None
    if status == 429 or (isinstance(status, int) and 500 <= status <= 599):
        return "transient", retry_after
    if isinstance(exc, (TimeoutError, ConnectionError, asyncio.TimeoutError)):
        return "transient", retry_after
    name = type(exc).__name__.lower()
    if any(marker in name for marker in ("timeout", "connection", "ratelimit")):
        return "transient", retry_after
    if isinstance(exc, CircuitBreakerOpen):
        return "transient", None
    return "permanent", None


def _is_rate_limit_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None)
    return status == 429 or "ratelimit" in type(exc).__name__.lower()
