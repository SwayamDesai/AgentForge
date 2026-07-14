from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def call_once(operation: Callable[[], T]) -> T:
    return operation()
