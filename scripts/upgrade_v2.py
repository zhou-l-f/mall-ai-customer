"""v2 数据库升级：新增向量/补偿表、扩展 AI 轨迹字段、写入客服 RBAC。

用法（PowerShell）::

    $env:DB_PASSWORD=[Environment]::GetEnvironmentVariable('DB_PASSWORD','Machine')
    $env:DEEPSEEK_API_KEY_MALL=[Environment]::GetEnvironmentVariable('DEEPSEEK_API_KEY_MALL','Machine')
    conda run -n mall python scripts/upgrade_v2.py

脚本是幂等的：已存在的列/表/角色/资源不会重复创建。
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sqlalchemy import text  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db import build_engine, build_sessionmaker, init_db  # noqa: E402
from app.services import embedding_service  # noqa: E402
from app.services.rbac_service import seed_cs_rbac  # noqa: E402

AI_RUN_COLUMNS: dict[str, str] = {
    "trace_id": "VARCHAR(36) NULL",
    "model": "VARCHAR(64) NULL",
    "user_feedback": "TEXT NULL",
    "normalized": "JSON NULL",
    "trace": "JSON NULL",
    "token_usage": "JSON NULL",
    "guardrail_flags": "JSON NULL",
}

# 高频列表查询的复合索引：(过滤列, 排序列)
COMPOSITE_INDEXES: dict[str, tuple[str, str]] = {
    "idx_cs_message_conversation_id_id": ("cs_message", "conversation_id, id"),
    "idx_cs_ai_run_conversation_created": ("cs_ai_run", "conversation_id, created_at"),
    "idx_cs_compensation_request_status_created": (
        "cs_compensation_request",
        "status, created_at",
    ),
}


async def _column_exists(conn, table: str, column: str) -> bool:
    result = await conn.execute(
        text(
            "SELECT COUNT(*) FROM information_schema.columns "
            "WHERE table_schema = DATABASE() AND table_name = :t AND column_name = :c"
        ),
        {"t": table, "c": column},
    )
    return bool(result.scalar_one())


async def _index_exists(conn, table: str, index: str) -> bool:
    result = await conn.execute(
        text(
            "SELECT COUNT(*) FROM information_schema.statistics "
            "WHERE table_schema = DATABASE() AND table_name = :t AND index_name = :i"
        ),
        {"t": table, "i": index},
    )
    return bool(result.scalar_one())


async def main() -> None:
    settings = get_settings()
    engine = build_engine(settings)
    sessionmaker = build_sessionmaker(engine)
    try:
        # 1) 新表（create_all 只建不存在的表）
        await init_db(engine, settings)

        # 2) 扩展 cs_ai_run
        async with engine.begin() as conn:
            for name, ddl in AI_RUN_COLUMNS.items():
                if not await _column_exists(conn, "cs_ai_run", name):
                    await conn.execute(
                        text(f"ALTER TABLE cs_ai_run ADD COLUMN {name} {ddl}")
                    )
                    print(f"[alter] cs_ai_run.{name} added")
            if not await _index_exists(conn, "cs_ai_run", "ix_cs_ai_run_trace_id"):
                await conn.execute(
                    text("CREATE INDEX ix_cs_ai_run_trace_id ON cs_ai_run (trace_id)")
                )
                print("[alter] ix_cs_ai_run_trace_id added")

        # 2.1) 列表查询复合索引
        async with engine.begin() as conn:
            for index, (table, columns) in COMPOSITE_INDEXES.items():
                if not await _index_exists(conn, table, index):
                    await conn.execute(
                        text(f"CREATE INDEX {index} ON {table} ({columns})")
                    )
                    print(f"[alter] {index} added")

        # 3) 客服角色、资源与演示账号
        demo_password = os.getenv("CS_DEMO_ADMIN_PASSWORD", "CsAgent@123")
        async with sessionmaker() as session:
            summary = await seed_cs_rbac(session, demo_password=demo_password)
            await session.commit()
            print(f"[rbac] {summary}")

            count = await embedding_service.reindex_all(
                session,
                dim=settings.embedding_dim,
                model=settings.embedding_model,
            )
            await session.commit()
            print(f"[vector] indexed {count} chunks")
        print("[done] v2 upgrade finished")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
