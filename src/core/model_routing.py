"""Typed model routes and concurrency-safe token reservations."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from src.core.config import Settings


class ModelRole(str, Enum):
    PLANNING = "planning"
    CODING = "coding"
    REPAIR = "repair"
    REVIEW = "review"
    SECURITY = "security"
    SUMMARIZATION = "summarization"
    CLASSIFICATION = "classification"
    GENERAL = "general"


class ProviderName(str, Enum):
    GROQ = "groq"
    # A second Groq organization is a genuinely separate rate-limit pool, so it
    # is modelled as its own provider: distinct credentials, distinct circuit
    # breaker, and an ordered position in the route rather than key rotation
    # hidden inside one provider.
    GROQ_SECONDARY = "groq_secondary"
    NVIDIA = "nvidia"
    OLLAMA = "ollama"
    CLAUDE = "claude"


class RouteCandidate(BaseModel):
    provider: ProviderName
    model: str = Field(min_length=1)


class ModelRoute(BaseModel):
    role: ModelRole
    candidates: list[RouteCandidate] = Field(min_length=1)
    max_output_tokens: int = Field(ge=32)
    max_attempts_per_provider: int = Field(default=2, ge=1, le=3)
    exact_cache_allowed: bool = False
    semantic_cache_allowed: bool = False


class ModelRouter:
    """Select ordered provider candidates; agents never choose providers."""

    def __init__(self, settings: "Settings") -> None:
        self.settings = settings

    def route(self, role: ModelRole) -> ModelRoute:
        provider = self.settings.llm_provider
        cloud_role = role not in {ModelRole.SUMMARIZATION, ModelRole.CLASSIFICATION}
        candidates: list[RouteCandidate] = []
        if provider == "nvidia" and cloud_role:
            candidates.extend(self._nvidia_candidates(role))
            candidates.extend(self._groq_candidates(role))
            candidates.append(self._ollama(role))
        elif provider == "groq" or provider == "nvidia" or (
            provider == "hybrid" and cloud_role
        ):
            # Repair is an escalation: the cheap pool already failed here, so the
            # strongest model goes first even though its credits are scarce.
            if role == ModelRole.REPAIR:
                candidates.extend(self._nvidia_candidates(role))
            candidates.extend(self._groq_candidates(role))
            if role != ModelRole.REPAIR:
                candidates.extend(self._nvidia_candidates(role))
            if self.settings.groq_fallback_to_ollama:
                candidates.append(self._ollama(role))
        elif provider == "claude":
            if self.settings.is_claude_enabled:
                candidates.append(
                    RouteCandidate(
                        provider=ProviderName.CLAUDE,
                        model=self.settings.claude_model,
                    )
                )
            candidates.append(self._ollama(role))
        else:
            candidates.append(self._ollama(role))
            if provider == "hybrid":
                candidates.extend(self._groq_candidates(role))
        if not candidates:
            raise RuntimeError(
                f"No configured model route for provider={provider}; configure credentials or enable fallback"
            )
        return ModelRoute(
            role=role,
            candidates=_dedupe(candidates),
            max_output_tokens=self._max_output(role),
            max_attempts_per_provider=self.settings.llm_transient_retry_attempts,
            # Only read-only, low-temperature workloads are cacheable. Plans
            # and any coding lifecycle decisions must always be freshly made.
            exact_cache_allowed=role in {ModelRole.SUMMARIZATION, ModelRole.CLASSIFICATION},
            semantic_cache_allowed=role in {
                ModelRole.SUMMARIZATION,
                ModelRole.CLASSIFICATION,
            },
        )

    def _groq_candidates(self, role: ModelRole) -> list[RouteCandidate]:
        """Return the configured Groq pools in the order they should be tried.

        The secondary pool is only offered when it is a real second pool: a
        distinct credential for a distinct organization.  Two keys from one
        organization share one bucket, so listing them twice would only add a
        pointless retry.
        """
        candidates: list[RouteCandidate] = []
        model = self._groq_model(role)
        if self.settings.is_groq_enabled:
            candidates.append(
                RouteCandidate(provider=ProviderName.GROQ, model=model)
            )
        if self.settings.is_groq_secondary_enabled:
            candidates.append(
                RouteCandidate(provider=ProviderName.GROQ_SECONDARY, model=model)
            )
        return candidates

    def _nvidia_candidates(self, role: ModelRole) -> list[RouteCandidate]:
        """Offer the NIM pool only for roles worth spending finite credits on.

        The free tier is a fixed credit pool, so cheap read-only roles stay on
        the daily-refreshing pools and local inference.
        """
        if not self.settings.is_nvidia_enabled:
            return []
        if role in {ModelRole.SUMMARIZATION, ModelRole.CLASSIFICATION}:
            return []
        model = self.settings.nvidia_coding_model or self.settings.nvidia_model
        return [RouteCandidate(provider=ProviderName.NVIDIA, model=model)]

    def _groq_model(self, role: ModelRole) -> str:
        configured = {
            ModelRole.PLANNING: self.settings.groq_planning_model,
            ModelRole.CODING: self.settings.groq_coding_model,
            ModelRole.REPAIR: self.settings.groq_coding_model,
            ModelRole.REVIEW: self.settings.groq_review_model,
            ModelRole.SECURITY: self.settings.groq_review_model,
            ModelRole.SUMMARIZATION: self.settings.groq_summary_model,
            ModelRole.CLASSIFICATION: self.settings.groq_summary_model,
        }.get(role, "")
        return configured or self.settings.groq_model

    def _ollama(self, role: ModelRole) -> RouteCandidate:
        model = (
            self.settings.ollama_summary_model
            if role in {ModelRole.SUMMARIZATION, ModelRole.CLASSIFICATION}
            else self.settings.ollama_coding_model
        )
        return RouteCandidate(provider=ProviderName.OLLAMA, model=model)

    def _max_output(self, role: ModelRole) -> int:
        if role in {ModelRole.PLANNING, ModelRole.SUMMARIZATION, ModelRole.CLASSIFICATION}:
            return self.settings.llm_small_output_token_limit
        return self.settings.llm_large_output_token_limit


def _dedupe(candidates: list[RouteCandidate]) -> list[RouteCandidate]:
    result: list[RouteCandidate] = []
    seen: set[tuple[str, str]] = set()
    for item in candidates:
        identity = (item.provider.value, item.model)
        if identity not in seen:
            seen.add(identity)
            result.append(item)
    return result


class TokenBudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class TokenReservation:
    reservation_id: UUID
    task_id: str
    reserved_tokens: int


class TokenUsageSnapshot(BaseModel):
    consumed_tokens: int = 0
    reserved_tokens: int = 0
    calls: int = 0
    observed_overshoot_tokens: int = 0


class GenerationRequest(BaseModel):
    messages: list[dict]
    tools: list[dict] | None = None
    role: ModelRole = ModelRole.GENERAL
    task_id: str | None = None
    repository_id: str | None = None
    revision: str | None = None
    span_name: str = "llm_generation"


class GenerationOutcome(BaseModel):
    index: int
    success: bool
    response: object | None = None
    error_type: str | None = None

    model_config = {"arbitrary_types_allowed": True}


class TokenLedger:
    """Reserve before concurrent calls, then reconcile with observed usage."""

    def __init__(self, task_limit: int) -> None:
        self.task_limit = task_limit
        self._lock = asyncio.Lock()
        self._usage: dict[str, TokenUsageSnapshot] = {}
        self._reservations: dict[UUID, TokenReservation] = {}

    async def reserve(
        self, task_id: str, estimated_input: int, max_output: int
    ) -> TokenReservation:
        amount = max(0, estimated_input) + max(0, max_output)
        async with self._lock:
            current = self._usage.setdefault(task_id, TokenUsageSnapshot())
            if current.consumed_tokens + current.reserved_tokens + amount > self.task_limit:
                raise TokenBudgetExceeded(
                    f"Task token budget exhausted ({self.task_limit} tokens)"
                )
            reservation = TokenReservation(uuid4(), task_id, amount)
            self._reservations[reservation.reservation_id] = reservation
            current.reserved_tokens += amount
            return reservation

    async def settle(
        self, reservation: TokenReservation, input_tokens: int, output_tokens: int
    ) -> None:
        async with self._lock:
            active = self._reservations.pop(reservation.reservation_id, None)
            if active is None:
                return
            current = self._usage[reservation.task_id]
            current.reserved_tokens = max(
                0, current.reserved_tokens - reservation.reserved_tokens
            )
            observed = max(0, input_tokens) + max(0, output_tokens)
            if observed > reservation.reserved_tokens:
                current.observed_overshoot_tokens += observed - reservation.reserved_tokens
                current.consumed_tokens = min(
                    self.task_limit,
                    current.consumed_tokens + reservation.reserved_tokens,
                )
                current.calls += 1
                raise TokenBudgetExceeded(
                    "Provider usage exceeded its conservative token reservation"
                )
            current.consumed_tokens += observed
            current.calls += 1

    async def release(self, reservation: TokenReservation) -> None:
        async with self._lock:
            active = self._reservations.pop(reservation.reservation_id, None)
            if active is None:
                return
            current = self._usage[reservation.task_id]
            current.reserved_tokens = max(
                0, current.reserved_tokens - reservation.reserved_tokens
            )

    def snapshot(self, task_id: str) -> TokenUsageSnapshot:
        return self._usage.get(task_id, TokenUsageSnapshot()).model_copy(deep=True)

    async def finish_task(self, task_id: str) -> TokenUsageSnapshot:
        """Return final accounting and release per-task ledger state."""
        async with self._lock:
            snapshot = self._usage.pop(task_id, TokenUsageSnapshot())
            stale = [key for key, value in self._reservations.items() if value.task_id == task_id]
            for key in stale:
                self._reservations.pop(key, None)
            return snapshot.model_copy(deep=True)
