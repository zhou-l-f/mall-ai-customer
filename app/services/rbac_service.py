"""客服管理员 RBAC 初始化。

在 mall 现有 RBAC 表中幂等补齐：
- 资源分类：客服中心
- 角色：客服管理员
- 资源：客服工作台、知识库管理、补偿审核、AI 轨迹
- 角色资源关系（以及后台工作台必需的 /admin/info、/admin/logout）
- 可选演示账号 csagent

这些数据属于 mall 的用户中心库，客服服务只负责初始化，不修改 mall-security。
"""

from __future__ import annotations

import logging
from datetime import datetime

import bcrypt
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import (
    ums_admin_role_relation_table,
    ums_admin_table,
    ums_resource_category_table,
    ums_resource_table,
    ums_role_resource_relation_table,
    ums_role_table,
)

logger = logging.getLogger(__name__)

CS_ROLE_NAME = "客服管理员"
CS_CATEGORY_NAME = "客服中心"
CS_RESOURCES: tuple[tuple[str, str, str], ...] = (
    ("客服工作台", "/api/agent/**", "客服会话、订单代查、AI 开关与人工回复"),
    ("客服知识库管理", "/api/agent/knowledge/**", "知识库 CRUD、向量索引与检索测试"),
    ("客服补偿审核", "/api/agent/compensation/**", "AI 补偿/退货退款协助申请的人工审核"),
    ("客服 AI 轨迹", "/api/agent/ai-runs/**", "查看 AI 决策轨迹与 token 消耗"),
)


async def _next_id(session: AsyncSession, table) -> int:
    current = (await session.execute(select(func.max(table.c.id)))).scalar()
    return int(current or 0) + 1


async def seed_cs_rbac(
    session: AsyncSession,
    *,
    demo_password: str = "",
    demo_username: str = "csagent",
    demo_nickname: str = "客服专员",
) -> dict:
    """幂等补齐客服角色、资源和演示账号，返回本次新建数量。"""
    created = {"category": 0, "role": 0, "resources": 0, "relations": 0, "admin": 0}

    now = datetime.now()
    category = (
        await session.execute(
            select(ums_resource_category_table).where(
                ums_resource_category_table.c.name == CS_CATEGORY_NAME
            )
        )
    ).mappings().first()
    if not category:
        category_id = await _next_id(session, ums_resource_category_table)
        await session.execute(
            ums_resource_category_table.insert().values(
                id=category_id, create_time=now, name=CS_CATEGORY_NAME, sort=9
            )
        )
        created["category"] = 1
    else:
        category_id = int(category["id"])

    role = (
        await session.execute(
            select(ums_role_table).where(ums_role_table.c.name == CS_ROLE_NAME)
        )
    ).mappings().first()
    if not role:
        role_id = await _next_id(session, ums_role_table)
        await session.execute(
            ums_role_table.insert().values(
                id=role_id,
                name=CS_ROLE_NAME,
                description="客服工作台、知识库与补偿审核",
                admin_count=0,
                create_time=now,
                status=1,
                sort=9,
            )
        )
        created["role"] = 1
    else:
        role_id = int(role["id"])

    resource_ids: list[int] = []
    for name, url, description in CS_RESOURCES:
        row = (
            await session.execute(
                select(ums_resource_table.c.id).where(ums_resource_table.c.url == url)
            )
        ).first()
        if row:
            resource_ids.append(int(row[0]))
            continue
        resource_id = await _next_id(session, ums_resource_table)
        await session.execute(
            ums_resource_table.insert().values(
                id=resource_id,
                create_time=now,
                name=name,
                url=url,
                description=description,
                category_id=category_id,
            )
        )
        resource_ids.append(resource_id)
        created["resources"] += 1

    # 客服管理员也需要能打开 mall-admin 并读取自己的信息/退出。
    for url in ("/admin/info", "/admin/logout"):
        row = (
            await session.execute(
                select(ums_resource_table.c.id).where(ums_resource_table.c.url == url)
            )
        ).first()
        if row:
            resource_ids.append(int(row[0]))

    for resource_id in dict.fromkeys(resource_ids):
        exists = (
            await session.execute(
                select(ums_role_resource_relation_table.c.id).where(
                    ums_role_resource_relation_table.c.role_id == role_id,
                    ums_role_resource_relation_table.c.resource_id == resource_id,
                )
            )
        ).first()
        if exists:
            continue
        relation_id = await _next_id(session, ums_role_resource_relation_table)
        await session.execute(
            ums_role_resource_relation_table.insert().values(
                id=relation_id, role_id=role_id, resource_id=resource_id
            )
        )
        created["relations"] += 1

    if demo_password:
        admin = (
            await session.execute(
                select(ums_admin_table.c.id).where(
                    ums_admin_table.c.username == demo_username
                )
            )
        ).first()
        if not admin:
            admin_id = await _next_id(session, ums_admin_table)
            password_hash = bcrypt.hashpw(
                demo_password.encode("utf-8"), bcrypt.gensalt()
            ).decode("utf-8")
            await session.execute(
                ums_admin_table.insert().values(
                    id=admin_id,
                    username=demo_username,
                    password=password_hash,
                    nick_name=demo_nickname,
                    email=f"{demo_username}@mall.local",
                    note="mall-customer 客服管理员演示账号",
                    create_time=now,
                    status=1,
                )
            )
            created["admin"] = 1
        else:
            admin_id = int(admin[0])
        linked = (
            await session.execute(
                select(ums_admin_role_relation_table.c.id).where(
                    ums_admin_role_relation_table.c.admin_id == admin_id,
                    ums_admin_role_relation_table.c.role_id == role_id,
                )
            )
        ).first()
        if not linked:
            relation_id = await _next_id(session, ums_admin_role_relation_table)
            await session.execute(
                ums_admin_role_relation_table.insert().values(
                    id=relation_id, admin_id=admin_id, role_id=role_id
                )
            )

    # 维护角色人数（仅统计启用管理员）
    count = (
        await session.execute(
            select(func.count(func.distinct(ums_admin_role_relation_table.c.admin_id)))
            .select_from(
                ums_admin_role_relation_table.join(
                    ums_admin_table,
                    ums_admin_table.c.id == ums_admin_role_relation_table.c.admin_id,
                )
            )
            .where(
                ums_admin_role_relation_table.c.role_id == role_id,
                ums_admin_table.c.status == 1,
            )
        )
    ).scalar_one()
    await session.execute(
        ums_role_table.update()
        .where(ums_role_table.c.id == role_id)
        .values(admin_count=int(count))
    )
    logger.info(
        "客服 RBAC 初始化完成 role_id=%s resources=%s created=%s",
        role_id,
        resource_ids,
        created,
    )
    return created


async def assign_role(
    session: AsyncSession, admin_id: int, role_name: str = CS_ROLE_NAME
) -> bool:
    """给指定管理员分配角色（幂等），返回是否新增关系。"""
    role = (
        await session.execute(
            select(ums_role_table.c.id).where(ums_role_table.c.name == role_name)
        )
    ).first()
    if not role:
        raise ValueError(f"角色不存在: {role_name}")
    exists = (
        await session.execute(
            select(ums_admin_role_relation_table.c.id).where(
                ums_admin_role_relation_table.c.admin_id == admin_id,
                ums_admin_role_relation_table.c.role_id == int(role[0]),
            )
        )
    ).first()
    if exists:
        return False
    relation_id = await _next_id(session, ums_admin_role_relation_table)
    await session.execute(
        ums_admin_role_relation_table.insert().values(
            id=relation_id, admin_id=admin_id, role_id=int(role[0])
        )
    )
    return True
