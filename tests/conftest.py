"""pytest 公共夹具：临时 SQLite + 真实应用生命周期。"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, insert, select

from app.auth import create_token
from app.config import Settings
from app.main import create_app
from app.models import (
    oms_order_item_table,
    oms_order_table,
    ums_admin_role_relation_table,
    ums_admin_table,
    ums_member_table,
    ums_role_table,
)
from app.services.rbac_service import CS_ROLE_NAME

ORDER_SN = "SK20261129000000000001"


@pytest_asyncio.fixture
async def settings(tmp_path):
    return Settings(
        database_url=f"sqlite+aiosqlite:///{(tmp_path / 'test.db').as_posix()}",
        checkpoint_path=(tmp_path / "checkpoints.sqlite3").as_posix(),
        auto_create_mall_tables=True,
        seed_knowledge=True,
        ai_enabled=False,
        deepseek_api_key="",
        redis_url="",
        environment="test",
    )


@pytest_asyncio.fixture
async def app(settings):
    application = create_app(settings)
    async with application.router.lifespan_context(application):
        yield application


@pytest_asyncio.fixture
async def seeded(app):
    now = datetime.now()
    async with app.state.sessionmaker() as session:
        await session.execute(
            insert(ums_member_table).values(
                id=1,
                username="testmember",
                password="x",
                nickname="测试会员",
                phone="13800000000",
                status=1,
                create_time=now,
            )
        )
        await session.execute(
            insert(ums_member_table).values(
                id=2,
                username="othermember",
                password="x",
                nickname="其他会员",
                phone="13900000000",
                status=1,
                create_time=now,
            )
        )
        # 启动时 rbac 可能已创建演示客服账号，这里按 username 幂等补齐，避免主键冲突
        admin_id = (
            await session.execute(
                select(ums_admin_table.c.id).where(
                    ums_admin_table.c.username == "admin"
                )
            )
        ).scalar()
        if admin_id is None:
            current_admin_id = (
                await session.execute(select(func.max(ums_admin_table.c.id)))
            ).scalar()
            admin_id = int(current_admin_id or 0) + 1
            await session.execute(
                insert(ums_admin_table).values(
                    id=admin_id,
                    username="admin",
                    password="x",
                    nick_name="客服小王",
                    status=1,
                    create_time=now,
                )
            )
        await session.execute(
            insert(oms_order_table).values(
                id=1,
                member_id=1,
                order_sn=ORDER_SN,
                create_time=now - timedelta(days=2),
                member_username="testmember",
                total_amount=199.00,
                pay_amount=189.00,
                freight_amount=0,
                pay_type=1,
                status=2,
                delete_status=0,
                delivery_company="顺丰速运",
                delivery_sn="SF1234567890",
                receiver_name="张三",
                receiver_phone="13800000000",
                receiver_province="广东省",
                receiver_city="深圳市",
                receiver_region="南山区",
                receiver_detail_address="科技园 1 号",
                payment_time=now - timedelta(days=2),
                delivery_time=now - timedelta(days=1),
            )
        )
        await session.execute(
            insert(oms_order_item_table).values(
                id=1,
                order_id=1,
                order_sn=ORDER_SN,
                product_id=100,
                product_name="测试商品",
                product_price=189.00,
                product_quantity=1,
                product_attr="黑色;M",
            )
        )
        role_id = (
            await session.execute(
                select(ums_role_table.c.id).where(
                    ums_role_table.c.name == CS_ROLE_NAME
                )
            )
        ).scalar_one()
        current_relation_id = (
            await session.execute(
                select(func.max(ums_admin_role_relation_table.c.id))
            )
        ).scalar()
        await session.execute(
            insert(ums_admin_role_relation_table).values(
                id=int(current_relation_id or 0) + 1,
                admin_id=admin_id,
                role_id=role_id,
            )
        )
        await session.commit()
    return {"order_sn": ORDER_SN, "member_id": 1, "admin_id": admin_id}


@pytest_asyncio.fixture
async def session(app):
    async with app.state.sessionmaker() as db_session:
        yield db_session


@pytest_asyncio.fixture
async def client(app, seeded):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as http:
        yield http


@pytest_asyncio.fixture
async def member_headers(settings):
    token = create_token("testmember", settings.jwt_member_secret)
    return {"Authorization": f"Bearer {token}"}


@pytest_asyncio.fixture
async def admin_headers(settings):
    token = create_token("admin", settings.jwt_admin_secret)
    return {"Authorization": f"Bearer {token}"}
