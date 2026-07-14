"""Canonical exact inference cache with strict workload allowlisting."""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from typing import Any

from src.core.model_routing import ModelRole
from src.core.models import LLMResponse


class ExactInferenceCache:
    """Bounded TTL cache; never accepts code, tool, review, or security roles."""

    _SAFE_ROLES = {
        ModelRole.SUMMARIZATION,
        ModelRole.CLASSIFICATION,
    }

    def __init__(self, ttl_seconds: int = 900, max_entries: int = 512) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._entries: OrderedDict[str, tuple[float, LLMResponse]] = OrderedDict()

    @classmethod
    def key(
        cls,
        *,
        provider: str,
        model: str,
        role: ModelRole,
        prompt_version: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        response_schema: dict[str, Any] | None,
        repository_id: str | None = None,
        revision: str | None = None,
    ) -> str:
        canonical = json.dumps(
            {
                "provider": provider,
                "model": model,
                "role": role.value,
                "prompt_version": prompt_version,
                "messages": messages,
                "tools": tools or [],
                "response_schema": response_schema,
                "repository_id": repository_id,
                "revision": revision,
            },
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(canonical.encode()).hexdigest()

    def get(self, role: ModelRole, key: str) -> LLMResponse | None:
        if role not in self._SAFE_ROLES:
            return None
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires_at, response = entry
        if expires_at <= time.monotonic():
            self._entries.pop(key, None)
            return None
        if response.tool_calls:
            self._entries.pop(key, None)
            return None
        self._entries.move_to_end(key)
        return response.model_copy(deep=True)

    def set(self, role: ModelRole, key: str, response: LLMResponse) -> bool:
        if role not in self._SAFE_ROLES or response.tool_calls:
            return False
        self._entries[key] = (
            time.monotonic() + self.ttl_seconds,
            response.model_copy(deep=True),
        )
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        return True
