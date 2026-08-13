"""Client-side pacing so a pool is asked for only what it can give.

A semaphore caps how many calls are in flight; it says nothing about throughput.
A provider that allows 8,000 tokens per minute will refuse the fourth 2,500-token
request in that minute no matter how few are concurrent, and on this system a
refusal is expensive twice over: the failed attempt still charges the run's token
budget, and repeated refusals trip the circuit breaker.

This module adds the missing half — a token bucket per pool, over both dimensions
providers actually enforce (tokens per minute and requests per minute).  Waiting
two seconds before a call is strictly cheaper than making it and being refused.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import structlog

logger = structlog.get_logger(__name__)


class RateLimitUnsatisfiable(RuntimeError):
    """Raised when a request can never fit, so waiting would be pointless."""


@dataclass
class _Bucket:
    """One continuously refilling allowance."""

    capacity: float
    refill_per_second: float
    available: float = field(default=0.0)
    updated_at: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        # Start full: a fresh process has not spent anything yet.
        self.available = self.capacity

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self.updated_at)
        self.available = min(
            self.capacity, self.available + elapsed * self.refill_per_second
        )
        self.updated_at = now

    def wait_seconds_for(self, cost: float, now: float) -> float:
        """Seconds until *cost* fits, or 0.0 when it fits already."""
        self._refill(now)
        if cost <= self.available:
            return 0.0
        if self.refill_per_second <= 0:
            return float("inf")
        return (cost - self.available) / self.refill_per_second

    def consume(self, cost: float, now: float) -> None:
        self._refill(now)
        self.available = max(0.0, self.available - cost)


class ProviderRateLimiter:
    """Paces calls to one pool across both limits a provider enforces.

    State is mutated across an ``await``, so every read-modify-write happens under
    a lock: without it, several coroutines each see enough allowance for a call
    that only one of them can actually afford.
    """

    def __init__(
        self,
        name: str,
        *,
        tokens_per_minute: int,
        requests_per_minute: int,
        max_wait_seconds: float = 60.0,
    ) -> None:
        self.name = name
        self.max_wait_seconds = max_wait_seconds
        self._lock = asyncio.Lock()
        self._token_bucket = (
            _Bucket(float(tokens_per_minute), tokens_per_minute / 60.0)
            if tokens_per_minute > 0
            else None
        )
        self._request_bucket = (
            _Bucket(float(requests_per_minute), requests_per_minute / 60.0)
            if requests_per_minute > 0
            else None
        )
        self.total_waits = 0
        self.total_wait_seconds = 0.0

    @property
    def enabled(self) -> bool:
        return self._token_bucket is not None or self._request_bucket is not None

    def _wait_needed(self, cost: float) -> float:
        now = time.monotonic()
        waits = [0.0]
        if self._token_bucket is not None:
            waits.append(self._token_bucket.wait_seconds_for(cost, now))
        if self._request_bucket is not None:
            waits.append(self._request_bucket.wait_seconds_for(1.0, now))
        return max(waits)

    def _consume(self, cost: float) -> None:
        now = time.monotonic()
        if self._token_bucket is not None:
            self._token_bucket.consume(cost, now)
        if self._request_bucket is not None:
            self._request_bucket.consume(1.0, now)

    async def acquire(self, cost: int) -> float:
        """Wait until *cost* tokens and one request fit, then reserve them.

        Returns the seconds spent waiting.  Raises when the request could never
        fit, because sleeping for a limit that will never be satisfied would hang
        the run instead of failing it.
        """
        if not self.enabled:
            return 0.0
        requested = max(1.0, float(cost))
        if self._token_bucket is not None and requested > self._token_bucket.capacity:
            # Larger than the whole allowance: pacing cannot help, but refusing
            # would mean the call is never made at all.  Providers meter over a
            # rolling window and often accept a burst, and the 429 path already
            # handles a refusal.  Spend what is available and let them decide.
            logger.warning(
                "rate_limit_call_exceeds_allowance",
                pool=self.name,
                cost=int(requested),
                capacity=int(self._token_bucket.capacity),
            )
            async with self._lock:
                self._consume(self._token_bucket.capacity)
            return 0.0
        waited = 0.0
        while True:
            async with self._lock:
                delay = self._wait_needed(requested)
                if delay <= 0.0:
                    self._consume(requested)
                    if waited:
                        self.total_waits += 1
                        self.total_wait_seconds += waited
                        logger.info(
                            "rate_limit_paced",
                            pool=self.name,
                            waited_seconds=round(waited, 2),
                            cost=int(requested),
                        )
                    return waited
            if waited + delay > self.max_wait_seconds:
                raise RateLimitUnsatisfiable(
                    f"{self.name} needs {delay:.1f}s more than the "
                    f"{self.max_wait_seconds:.0f}s pacing limit allows"
                )
            # Sleep outside the lock so other callers can be served meanwhile.
            started = time.monotonic()
            await asyncio.sleep(delay)
            # Observed elapsed, not the requested delay: a loaded loop overshoots,
            # and the pacing limit must bound real wall time.
            waited += max(delay, time.monotonic() - started)

    async def refund(self, cost: int) -> None:
        """Return an allowance reserved for a call that was never made.

        A connection error or an open breaker spends nothing at the provider, so
        holding the debit would pace the very retries meant to recover the run.
        A 429 is not refunded: the provider counted that one.
        """
        if not self.enabled:
            return
        requested = max(1.0, float(cost))
        async with self._lock:
            now = time.monotonic()
            if self._token_bucket is not None:
                self._token_bucket._refill(now)
                self._token_bucket.available = min(
                    self._token_bucket.capacity,
                    self._token_bucket.available + requested,
                )
            if self._request_bucket is not None:
                self._request_bucket._refill(now)
                self._request_bucket.available = min(
                    self._request_bucket.capacity,
                    self._request_bucket.available + 1.0,
                )

    def snapshot(self) -> dict[str, float]:
        now = time.monotonic()
        if self._token_bucket is not None:
            self._token_bucket._refill(now)
        if self._request_bucket is not None:
            self._request_bucket._refill(now)
        return {
            "available_tokens": (
                self._token_bucket.available if self._token_bucket else -1.0
            ),
            "available_requests": (
                self._request_bucket.available if self._request_bucket else -1.0
            ),
            "waits": float(self.total_waits),
            "wait_seconds": round(self.total_wait_seconds, 2),
        }
