from servicekit.cache import TTLCache


def test_cache_uses_injected_clock_and_evicts_expired_items() -> None:
    now = [10.0]
    cache = TTLCache(5, clock=lambda: now[0])
    cache.set("k", "v")
    now[0] = 14.9
    assert cache.get("k") == "v"
    now[0] = 15.0
    assert cache.get("k") is None
    assert "k" not in cache._items
