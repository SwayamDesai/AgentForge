"""Signed, expiring, task-scoped and one-use human approvals."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import os
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol
from uuid import UUID, uuid4
from pathlib import Path

from src.approvals.models import ApprovalRequest, ApprovalStatus


class ApprovalStore(Protocol):
    async def create(self, request: ApprovalRequest) -> None: ...
    async def list_task(self, task_id: UUID) -> list[ApprovalRequest]: ...
    async def get(self, request_id: UUID) -> ApprovalRequest | None: ...
    async def decide(self, request_id: UUID, status: ApprovalStatus, token: str | None, decided_by: str) -> bool: ...
    async def consume(self, request_id: UUID, token: str) -> bool: ...


class InMemoryApprovalStore:
    """Concurrency-safe store for local development and unit tests."""

    def __init__(self) -> None:
        self._items: dict[UUID, ApprovalRequest] = {}
        self._tokens: dict[UUID, str] = {}
        self._lock = asyncio.Lock()

    async def create(self, request: ApprovalRequest) -> None:
        async with self._lock:
            self._items[request.request_id] = request

    async def list_task(self, task_id: UUID) -> list[ApprovalRequest]:
        async with self._lock:
            return sorted(
                (item.model_copy(deep=True) for item in self._items.values() if item.task_id == task_id),
                key=lambda item: item.created_at,
            )

    async def get(self, request_id: UUID) -> ApprovalRequest | None:
        async with self._lock:
            item = self._items.get(request_id)
            return item.model_copy(deep=True) if item else None

    async def decide(self, request_id: UUID, status: ApprovalStatus, token: str | None, decided_by: str) -> bool:
        async with self._lock:
            item = self._items.get(request_id)
            if not item or item.status != ApprovalStatus.PENDING or item.expires_at <= _now():
                return False
            self._items[request_id] = item.model_copy(
                update={"status": status, "decided_at": _now(), "decided_by": decided_by}
            )
            if token:
                self._tokens[request_id] = token
            return True

    async def consume(self, request_id: UUID, token: str) -> bool:
        async with self._lock:
            item = self._items.get(request_id)
            expected = self._tokens.get(request_id)
            if (
                not item
                or item.status != ApprovalStatus.APPROVED
                or item.expires_at <= _now()
                or not expected
                or not hmac.compare_digest(expected, token)
            ):
                return False
            self._tokens.pop(request_id, None)
            self._items[request_id] = item.model_copy(update={"status": ApprovalStatus.CONSUMED})
            return True


class RedisApprovalStore:
    """Redis store whose Lua consume operation makes approvals one-use atomically."""

    _CONSUME = """
    local raw = redis.call('GET', KEYS[1])
    if not raw then return 0 end
    local item = cjson.decode(raw)
    if item.status ~= 'approved' or item.token ~= ARGV[1] then return 0 end
    item.status = 'consumed'; item.token = nil
    redis.call('SET', KEYS[1], cjson.encode(item), 'KEEPTTL')
    return 1
    """

    def __init__(self, redis: Any, prefix: str = "agentforge:approval") -> None:
        self.redis = redis
        self.prefix = prefix

    def _key(self, request_id: UUID) -> str:
        return f"{self.prefix}:request:{request_id}"

    def _task_key(self, task_id: UUID) -> str:
        return f"{self.prefix}:task:{task_id}"

    async def create(self, request: ApprovalRequest) -> None:
        ttl = max(1, int((request.expires_at - _now()).total_seconds()))
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.set(self._key(request.request_id), _stored_json(request), ex=ttl)
            pipe.sadd(self._task_key(request.task_id), str(request.request_id))
            pipe.expire(self._task_key(request.task_id), ttl + 300)
            await pipe.execute()

    async def list_task(self, task_id: UUID) -> list[ApprovalRequest]:
        ids = await self.redis.smembers(self._task_key(task_id))
        if not ids:
            return []
        values = await self.redis.mget([self._key(UUID(value)) for value in ids])
        items = [_public_record(value) for value in values if value]
        return sorted(items, key=lambda item: item.created_at)

    async def get(self, request_id: UUID) -> ApprovalRequest | None:
        raw = await self.redis.get(self._key(request_id))
        return _public_record(raw) if raw else None

    async def decide(self, request_id: UUID, status: ApprovalStatus, token: str | None, decided_by: str) -> bool:
        key = self._key(request_id)
        async with self.redis.pipeline(transaction=True) as pipe:
            while True:
                try:
                    await pipe.watch(key)
                    raw = await pipe.get(key)
                    if not raw:
                        return False
                    data = json.loads(raw)
                    if data["status"] != "pending" or datetime.fromisoformat(data["expires_at"]) <= _now():
                        return False
                    data["status"] = status.value
                    data["decided_at"] = _now().isoformat()
                    data["decided_by"] = decided_by
                    if token:
                        data["token"] = token
                    ttl = await pipe.ttl(key)
                    pipe.multi()
                    pipe.set(key, json.dumps(data, separators=(",", ":")), ex=max(1, ttl))
                    await pipe.execute()
                    return True
                except Exception as exc:
                    if type(exc).__name__ == "WatchError":
                        continue
                    raise

    async def consume(self, request_id: UUID, token: str) -> bool:
        return bool(await self.redis.eval(self._CONSUME, 1, self._key(request_id), token))


class ApprovalService:
    """Creates approvals only from exact runtime attempts and verifies their binding."""

    def __init__(
        self,
        store: ApprovalStore,
        signing_key: str,
        *,
        ttl_seconds: int = 300,
        wait_seconds: int = 300,
        poll_seconds: float = 0.5,
    ) -> None:
        self.store = store
        self._key = signing_key.encode()
        self.ttl_seconds = ttl_seconds
        self.wait_seconds = wait_seconds
        self.poll_seconds = poll_seconds

    @property
    def enabled(self) -> bool:
        return len(self._key) >= 32

    async def request(self, task_id: UUID, actor: str, tool_name: str, arguments: dict[str, Any]) -> ApprovalRequest:
        if not self.enabled:
            raise RuntimeError("Human approval signing key is not configured")
        now = _now()
        request = ApprovalRequest(
            request_id=uuid4(), task_id=task_id, actor=actor, tool_name=tool_name,
            argument_names=sorted(arguments), argument_summary=_safe_summary(arguments),
            args_hash=_args_hash(arguments), status=ApprovalStatus.PENDING,
            created_at=now, expires_at=now + timedelta(seconds=self.ttl_seconds),
        )
        await self.store.create(request)
        return request

    async def decide(self, task_id: UUID, request_id: UUID, approve: bool, decided_by: str = "operator") -> bool:
        request = await self.store.get(request_id)
        if not request or request.task_id != task_id:
            return False
        status = ApprovalStatus.APPROVED if approve else ApprovalStatus.REJECTED
        token = self._sign(request) if approve else None
        return await self.store.decide(request_id, status, token, decided_by)

    async def await_decision(self, request: ApprovalRequest) -> ApprovalStatus:
        deadline = asyncio.get_running_loop().time() + min(
            self.wait_seconds, max(0.0, (request.expires_at - _now()).total_seconds())
        )
        while asyncio.get_running_loop().time() < deadline:
            current = await self.store.get(request.request_id)
            if not current:
                return ApprovalStatus.EXPIRED
            if current.status == ApprovalStatus.REJECTED:
                return ApprovalStatus.REJECTED
            if current.status == ApprovalStatus.CONSUMED:
                return ApprovalStatus.REJECTED
            if current.status == ApprovalStatus.EXPIRED:
                return ApprovalStatus.EXPIRED
            if current.status == ApprovalStatus.APPROVED:
                token = self._sign(request)
                if self._verify(token, request) and await self.store.consume(request.request_id, token):
                    return ApprovalStatus.CONSUMED
                return ApprovalStatus.REJECTED
            await asyncio.sleep(self.poll_seconds)
        return ApprovalStatus.EXPIRED

    async def list_task(self, task_id: UUID) -> list[ApprovalRequest]:
        return await self.store.list_task(task_id)

    def _sign(self, request: ApprovalRequest) -> str:
        claims = {
            "request_id": str(request.request_id), "task_id": str(request.task_id),
            "actor": request.actor, "tool_name": request.tool_name,
            "args_hash": request.args_hash, "exp": int(request.expires_at.timestamp()),
            # Stable per-request nonce: decide() and consume() can run in
            # different processes while the token remains non-transferable.
            "nonce": hmac.new(self._key, str(request.request_id).encode(), hashlib.sha256).hexdigest()[:32],
        }
        body = _b64(json.dumps(claims, sort_keys=True, separators=(",", ":")).encode())
        signature = _b64(hmac.new(self._key, body.encode(), hashlib.sha256).digest())
        return f"{body}.{signature}"

    def _verify(self, token: str, request: ApprovalRequest) -> bool:
        try:
            body, signature = token.split(".", 1)
            expected = _b64(hmac.new(self._key, body.encode(), hashlib.sha256).digest())
            claims = json.loads(_unb64(body))
            return (
                hmac.compare_digest(signature, expected)
                and claims["request_id"] == str(request.request_id)
                and claims["task_id"] == str(request.task_id)
                and claims["actor"] == request.actor
                and claims["tool_name"] == request.tool_name
                and claims["args_hash"] == request.args_hash
                and int(claims["exp"]) >= int(_now().timestamp())
            )
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            return False


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _args_hash(arguments: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(arguments, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _safe_summary(arguments: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key, value in arguments.items():
        if key == "content":
            summary[key] = {"sha256": hashlib.sha256(str(value).encode()).hexdigest(), "characters": len(str(value))}
        elif isinstance(value, str):
            summary[key] = value[:240]
        elif isinstance(value, (bool, int, float)) or value is None:
            summary[key] = value
        else:
            summary[key] = type(value).__name__
    return summary


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode()


def _unb64(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _stored_json(request: ApprovalRequest) -> str:
    return request.model_dump_json()


def _public_record(raw: str) -> ApprovalRequest:
    data = json.loads(raw)
    data.pop("token", None)
    return ApprovalRequest.model_validate(data)


def resolve_approval_signing_key(configured_key: str, key_file: Path) -> str:
    """Load or create one local 0600 key shared by API and worker processes."""
    if len(configured_key.encode()) >= 32:
        return configured_key
    key_path = key_file.expanduser().resolve()
    key_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        return key_path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        generated = secrets.token_hex(32)
        try:
            fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(generated)
            return generated
        except FileExistsError:
            return key_path.read_text(encoding="utf-8").strip()
