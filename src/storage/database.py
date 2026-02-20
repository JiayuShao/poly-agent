"""Async SQLAlchemy engine and session management."""

from __future__ import annotations

from pathlib import Path

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from config.settings import settings

logger = structlog.get_logger()

# Ensure data directory exists for SQLite
if settings.database_url.startswith("sqlite"):
    db_path = settings.database_url.split("///")[-1]
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

_is_sqlite = "sqlite" in settings.database_url

engine = create_async_engine(
    settings.database_url,
    echo=False,
    **(
        {"connect_args": {"check_same_thread": False, "timeout": 30}}
        if _is_sqlite
        else {"pool_size": 10, "max_overflow": 20}
    ),
)

async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def init_db() -> None:
    """Create all tables (for dev — use Alembic in prod)."""
    from src.storage.orm_models import Base

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        # Enable WAL mode for SQLite — allows concurrent reads during writes
        if _is_sqlite:
            await conn.execute(__import__("sqlalchemy").text("PRAGMA journal_mode=WAL"))
            await conn.execute(__import__("sqlalchemy").text("PRAGMA busy_timeout=5000"))
    logger.info("database_initialized", url=settings.database_url)


async def get_session() -> AsyncSession:
    """Get a new async session."""
    async with async_session() as session:
        return session
