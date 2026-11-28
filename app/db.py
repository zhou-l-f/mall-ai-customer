"""数据库连接与会话管理。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Request
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from app.config import Settings
from app.models import Base, mall_metadata


def build_engine(settings: Settings) -> AsyncEngine:
    url = settings.sqlalchemy_url
    kwargs: dict = {"echo": settings.db_echo, "pool_pre_ping": True}
    if url.startswith("sqlite"):
        # SQLite 测试库不缓存连接，避免跨事件循环复用连接
        kwargs["poolclass"] = NullPool
    else:
        kwargs["pool_size"] = settings.db_pool_size
        kwargs["max_overflow"] = settings.db_max_overflow
        kwargs["pool_recycle"] = 1800
    return create_async_engine(url, **kwargs)


def build_sessionmaker(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False, autoflush=False)


async def init_db(engine: AsyncEngine, settings: Settings) -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        if settings.auto_create_mall_tables:
            await conn.run_sync(mall_metadata.create_all)


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    """FastAPI 依赖：每个请求一个会话。"""
    sessionmaker = request.app.state.sessionmaker
    async with sessionmaker() as session:
        yield session


@asynccontextmanager
async def session_scope(app) -> AsyncIterator[AsyncSession]:
    sessionmaker = app.state.sessionmaker
    async with sessionmaker() as session:
        yield session
