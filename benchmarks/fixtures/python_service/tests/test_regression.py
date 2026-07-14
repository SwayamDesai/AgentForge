from decimal import Decimal

from servicekit.api import serialize_user
from servicekit.cache import TTLCache
from servicekit.pagination import paginate
from servicekit.parsing import parse_int
from servicekit.pricing import calculate_total
from servicekit.models import User
from servicekit.text import slugify


def test_existing_public_behaviour() -> None:
    assert slugify("Hello World") == "hello-world"
    cache = TTLCache(60)
    cache.set("answer", 42)
    assert cache.get("answer") == 42
    assert paginate([1, 2, 3], 1, 2) == [1, 2]
    assert parse_int("7") == 7
    assert calculate_total([Decimal("10.00")], Decimal("10")) == Decimal("9.00")
    assert serialize_user(User("Ada", "Lovelace"))["first_name"] == "Ada"
