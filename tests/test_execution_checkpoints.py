"""Focused checks for the durable graph checkpoint integration."""

from __future__ import annotations

import pytest

from src.core.config import Settings
from src.execution import checkpoint_dsn, open_checkpointer


def test_checkpoint_dsn_uses_psycopg_driver_url() -> None:
    assert checkpoint_dsn(
        "postgresql+asyncpg://agent:password@localhost:5432/database"
    ) == "postgresql://agent:password@localhost:5432/database"


@pytest.mark.asyncio
async def test_memory_checkpointer_is_explicit_test_fallback() -> None:
    settings = Settings(_env_file=None, execution_durable_checkpoints=False)
    async with open_checkpointer(settings) as checkpointer:
        assert checkpointer is not None
