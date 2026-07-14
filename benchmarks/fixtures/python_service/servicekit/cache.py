import time
from typing import Any


class TTLCache:
    def __init__(self, ttl_seconds: float) -> None:
        self.ttl_seconds = ttl_seconds
        self._items: dict[str, tuple[float, Any]] = {}

    def set(self, key: str, value: Any) -> None:
        self._items[key] = (time.monotonic(), value)

    def get(self, key: str, default: Any = None) -> Any:
        created, value = self._items.get(key, (0.0, default))
        if created and time.monotonic() - created < self.ttl_seconds:
            return value
        return default
