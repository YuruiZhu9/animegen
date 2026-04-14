"""数据库连接管理"""

from pathlib import Path
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from api.core.config import get_config


class Base(DeclarativeBase):
    pass


class Database:
    def __init__(self, db_path: str = None):
        cfg = get_config()
        self.db_path = Path(db_path or cfg.database.path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_async_engine(
            f"sqlite+aiosqlite:///{self.db_path}",
            echo=False,
        )
        self.session_factory = async_sessionmaker(
            self.engine, class_=AsyncSession, expire_on_commit=False
        )

    async def init(self):
        # 导入所有模型，确保它们在 Base.metadata 上注册
        from api.db import models  # noqa: F401
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def get_session(self) -> AsyncGenerator[AsyncSession, None]:
        async with self.session_factory() as session:
            yield session

    async def close(self):
        await self.engine.dispose()


_db: Database | None = None


async def get_db() -> Database:
    global _db
    if _db is None:
        _db = Database()
        await _db.init()
    return _db


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    db = await get_db()
    async for session in db.get_session():
        yield session
