#!/usr/bin/env python3
"""Create all PostgreSQL tables (idempotent — safe to run multiple times)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.config import Settings
from src.core.database import Database
import structlog

structlog.configure(processors=[structlog.dev.ConsoleRenderer()])
logger = structlog.get_logger()


async def main() -> None:
    settings = Settings()
    logger.info("setup_db_start", postgres_url=settings.postgres_url.split("@")[-1])

    db = Database(settings)
    await db.init_db()
    await db.close()

    logger.info("setup_db_complete", message="All tables created (or already exist)")


if __name__ == "__main__":
    asyncio.run(main())
