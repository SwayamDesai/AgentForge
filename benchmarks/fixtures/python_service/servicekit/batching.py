from typing import TypeVar

T = TypeVar("T")


def flatten(groups: list[list[T]]) -> list[T]:
    return [item for group in groups for item in group]
