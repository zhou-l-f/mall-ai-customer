"""JWT 鉴权。

与 mall_backend/mall-security 的 JwtTokenUtil 保持一致：
- mall-security 使用 Hutool JWTUtil.createToken(payload, key)，实际签发 HS256；
  为兼容历史 Token，这里同时接受 HS256 / HS512
- 请求头 Authorization: Bearer <token>
- payload.sub 为用户名，payload.exp 为毫秒时间戳
- 会员 Token 使用 jwt.secret=mall-portal-secret
- 管理员 Token 使用 jwt.secret=mall-admin-secret
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

import jwt
from fastapi import Depends, Header, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.db import get_session
from app.models import (
    ums_admin_role_relation_table,
    ums_admin_table,
    ums_member_table,
    ums_resource_table,
    ums_role_resource_relation_table,
    ums_role_table,
)

# mall-security 的 Hutool JWTUtil.createToken(payload, key) 默认签发 HS256；
# 部分历史实现/网关可能使用 HS512，解码时两种都接受。
ALGORITHM = "HS256"
SUPPORTED_ALGORITHMS = ["HS256", "HS512"]


class AuthError(Exception):
    """鉴权失败。"""

    def __init__(self, message: str = "未登录或登录已过期", status_code: int = 401):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(slots=True)
class Principal:
    kind: Literal["member", "admin"]
    id: int
    username: str
    nickname: str = ""
    icon: str | None = None
    roles: list[str] = field(default_factory=list)
    resources: list[str] = field(default_factory=list)

    @property
    def display_name(self) -> str:
        return self.nickname or self.username

    def has_any_role(self, names: list[str]) -> bool:
        return bool(set(self.roles) & set(names))


def extract_bearer(authorization: str | None, settings: Settings) -> str | None:
    if not authorization:
        return None
    head = settings.jwt_token_head
    if not authorization.startswith(head):
        return None
    token = authorization[len(head) :].strip()
    return token or None


def decode_token(token: str, secret: str, settings: Settings) -> dict | None:
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=SUPPORTED_ALGORITHMS,
            options={"verify_exp": False, "verify_aud": False},
        )
    except jwt.InvalidTokenError:
        return None

    exp = payload.get("exp")
    if exp is not None:
        try:
            if float(exp) < (time.time() - settings.jwt_clock_skew_seconds) * 1000:
                return None
        except (TypeError, ValueError):
            return None
    if not payload.get("sub"):
        return None
    return payload


def create_token(
    username: str,
    secret: str,
    expires_seconds: int = 7 * 24 * 3600,
) -> str:
    """生成本地联调用的 Token（与 Java 端格式一致，毫秒 exp）。"""
    issued_at = int(time.time() * 1000)
    payload = {
        "sub": username,
        "created": issued_at,
        "exp": issued_at + expires_seconds * 1000,
    }
    return jwt.encode(payload, secret, algorithm=ALGORITHM)


async def _load_member(session: AsyncSession, username: str) -> Principal | None:
    row = (
        await session.execute(
            select(
                ums_member_table.c.id,
                ums_member_table.c.username,
                ums_member_table.c.nickname,
                ums_member_table.c.icon,
                ums_member_table.c.status,
            ).where(ums_member_table.c.username == username)
        )
    ).mappings().first()
    if not row or row["status"] != 1:
        return None
    return Principal(
        kind="member",
        id=int(row["id"]),
        username=row["username"],
        nickname=row["nickname"] or row["username"],
        icon=row["icon"],
    )


async def _load_admin(session: AsyncSession, username: str) -> Principal | None:
    row = (
        await session.execute(
            select(
                ums_admin_table.c.id,
                ums_admin_table.c.username,
                ums_admin_table.c.nick_name,
                ums_admin_table.c.icon,
                ums_admin_table.c.status,
            ).where(ums_admin_table.c.username == username)
        )
    ).mappings().first()
    if not row or row["status"] != 1:
        return None
    roles = (
        await session.execute(
            select(ums_role_table.c.name)
            .select_from(
                ums_role_table.join(
                    ums_admin_role_relation_table,
                    ums_role_table.c.id == ums_admin_role_relation_table.c.role_id,
                )
            )
            .where(ums_admin_role_relation_table.c.admin_id == row["id"])
        )
    ).scalars().all()
    resources = (
        await session.execute(
            select(ums_resource_table.c.url)
            .select_from(
                ums_resource_table.join(
                    ums_role_resource_relation_table,
                    ums_resource_table.c.id
                    == ums_role_resource_relation_table.c.resource_id,
                ).join(
                    ums_role_table,
                    ums_role_table.c.id == ums_role_resource_relation_table.c.role_id,
                ).join(
                    ums_admin_role_relation_table,
                    ums_admin_role_relation_table.c.role_id == ums_role_table.c.id,
                )
            )
            .where(ums_admin_role_relation_table.c.admin_id == row["id"])
            .distinct()
        )
    ).scalars().all()
    return Principal(
        kind="admin",
        id=int(row["id"]),
        username=row["username"],
        nickname=row["nick_name"] or row["username"],
        icon=row["icon"],
        roles=[r for r in roles if r],
        resources=[r for r in resources if r],
    )


async def authenticate(
    session: AsyncSession,
    token: str,
    settings: Settings,
    realm: Literal["member", "admin"] | None = None,
) -> Principal | None:
    """校验 Token 并加载当前登录用户。

    realm 为空时先按会员校验，再按管理员校验；两个系统 Token 使用不同密钥，
    因此不会互相冒用。
    """
    if realm in (None, "member"):
        payload = decode_token(token, settings.jwt_member_secret, settings)
        if payload:
            principal = await _load_member(session, str(payload["sub"]))
            if principal:
                return principal
    if realm in (None, "admin"):
        payload = decode_token(token, settings.jwt_admin_secret, settings)
        if payload:
            principal = await _load_admin(session, str(payload["sub"]))
            if principal:
                return principal
    return None


def _extract_from_header(authorization: str | None, settings: Settings) -> str:
    token = extract_bearer(authorization, settings)
    if not token:
        raise AuthError()
    return token


async def get_principal(
    request: Request,
    authorization: str | None = Header(default=None, alias="Authorization"),
    session: AsyncSession = Depends(get_session),
) -> Principal:
    settings: Settings = request.app.state.settings
    token = _extract_from_header(authorization, settings)
    principal = await authenticate(session, token, settings)
    if not principal:
        raise AuthError()
    return principal


async def get_member(
    request: Request,
    authorization: str | None = Header(default=None, alias="Authorization"),
    session: AsyncSession = Depends(get_session),
) -> Principal:
    settings: Settings = request.app.state.settings
    token = _extract_from_header(authorization, settings)
    principal = await authenticate(session, token, settings, realm="member")
    if not principal:
        raise AuthError("请使用商城会员账号登录")
    return principal


async def get_admin(
    request: Request,
    authorization: str | None = Header(default=None, alias="Authorization"),
    session: AsyncSession = Depends(get_session),
) -> Principal:
    settings: Settings = request.app.state.settings
    token = _extract_from_header(authorization, settings)
    principal = await authenticate(session, token, settings, realm="admin")
    if not principal:
        raise AuthError("请使用后台管理员账号登录")
    return principal


async def get_cs_agent(
    request: Request,
    principal: Principal = Depends(get_admin),
) -> Principal:
    """客服侧接口：要求“客服管理员”或“超级管理员”角色。

    客服服务复用 mall-admin 的 RBAC 数据，但权限判定在 FastAPI 侧完成；
    mall-admin 只负责登录和签发 Token。
    """
    settings: Settings = request.app.state.settings
    if not principal.has_any_role(settings.cs_agent_role_list):
        raise AuthError(
            "当前账号没有客服工作台权限，请联系超级管理员分配“客服管理员”角色",
            status_code=403,
        )
    return principal
