"""FastAPI middleware: rate limiting, request logging, CORS, and idempotency.

Patterns implemented
--------------------
Rate Limiting  — token bucket per client IP stored in Redis (default 60 req/min)
Idempotency    — if Idempotency-Key header matches a cached result, return it
Request Logging — every request logged with structlog (method, path, status, latency)
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import time
from typing import Any

import structlog
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import JSONResponse

logger = structlog.get_logger(__name__)

_RATE_LIMIT_WINDOW = 60        # seconds
_RATE_LIMIT_MAX_REQUESTS = 60  # requests per window per IP
_IDEMPOTENCY_TTL = 86400       # 24 hours


class LocalOnlyMiddleware(BaseHTTPMiddleware):
    """Reject non-loopback clients while host command execution is enabled.

    Forwarded headers are intentionally ignored; this prototype is not safe to
    publish behind a reverse proxy until authenticated, containerized execution
    exists.
    """

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        host = request.client.host if request.client else ""
        try:
            is_loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            is_loopback = host == "testclient"
        if not is_loopback:
            return JSONResponse(status_code=403, content={"detail": "Local access only"})
        return await call_next(request)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Token-bucket rate limiter backed by Redis.

    Each unique IP gets a counter that expires after _RATE_LIMIT_WINDOW seconds.
    On bucket exhaustion a 429 response is returned with a Retry-After header.
    """

    def __init__(self, app: Any, redis_url: str) -> None:
        super().__init__(app)
        self._redis_url = redis_url
        self._redis: Any = None

    async def _get_redis(self) -> Any:
        if self._redis is None:
            try:
                import redis.asyncio as aioredis
                self._redis = await aioredis.from_url(self._redis_url, decode_responses=True)
            except Exception:
                return None
        return self._redis

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        client_ip = request.client.host if request.client else "unknown"
        redis = await self._get_redis()

        if redis:
            bucket_key = f"rate:{client_ip}"
            try:
                count = await redis.incr(bucket_key)
                if count == 1:
                    await redis.expire(bucket_key, _RATE_LIMIT_WINDOW)
                if count > _RATE_LIMIT_MAX_REQUESTS:
                    ttl = await redis.ttl(bucket_key)
                    return JSONResponse(
                        status_code=429,
                        content={"detail": "Too many requests"},
                        headers={"Retry-After": str(max(ttl, 1))},
                    )
            except Exception as exc:
                logger.warning("rate_limit_redis_error", error=str(exc))

        return await call_next(request)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Logs every HTTP request with structlog."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            latency_ms=elapsed_ms,
            client=request.client.host if request.client else "unknown",
        )
        return response


class IdempotencyMiddleware(BaseHTTPMiddleware):
    """Returns cached response when Idempotency-Key header matches a stored result.

    Only applied to POST requests — GET/DELETE are inherently idempotent.
    """

    def __init__(self, app: Any, redis_url: str) -> None:
        super().__init__(app)
        self._redis_url = redis_url
        self._redis: Any = None

    async def _get_redis(self) -> Any:
        if self._redis is None:
            try:
                import redis.asyncio as aioredis
                self._redis = await aioredis.from_url(self._redis_url, decode_responses=True)
            except Exception:
                return None
        return self._redis

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.method != "POST":
            return await call_next(request)
        # Approval decisions are security transitions, not replayable business
        # responses. The approval store itself enforces one decision/consume.
        if "/approvals/" in request.url.path:
            return await call_next(request)

        idem_key = request.headers.get("Idempotency-Key")
        if not idem_key:
            return await call_next(request)

        redis = await self._get_redis()
        if redis:
            cache_key = f"idem:{hashlib.sha256(idem_key.encode()).hexdigest()}"
            try:
                cached = await redis.get(cache_key)
                if cached:
                    logger.info("idempotency_hit", key=idem_key[:16])
                    data = json.loads(cached)
                    return JSONResponse(
                        status_code=data["status_code"],
                        content=data["body"],
                        headers={"X-Idempotency-Replayed": "true"},
                    )
            except Exception:
                pass

        response = await call_next(request)

        # Cache successful POST responses
        if redis and response.status_code < 300:
            try:
                body = b""
                async for chunk in response.body_iterator:
                    body += chunk
                payload = json.dumps({
                    "status_code": response.status_code,
                    "body": json.loads(body),
                })
                await redis.setex(cache_key, _IDEMPOTENCY_TTL, payload)
                return Response(
                    content=body,
                    status_code=response.status_code,
                    headers=dict(response.headers),
                    media_type=response.media_type,
                )
            except Exception:
                pass

        return response
