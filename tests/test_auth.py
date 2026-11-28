"""鉴权与健康检查测试。"""

from __future__ import annotations

import time

import jwt

from app.auth import ALGORITHM


async def test_health(client):
    response = await client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["ai"] == "fallback"


async def test_me_as_member(client, member_headers):
    response = await client.get("/api/auth/me", headers=member_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["kind"] == "member"
    assert body["username"] == "testmember"
    assert body["nickname"] == "测试会员"


async def test_me_as_admin(client, admin_headers):
    response = await client.get("/api/auth/me", headers=admin_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["kind"] == "admin"
    assert body["username"] == "admin"


async def test_missing_token(client):
    response = await client.get("/api/auth/me")
    assert response.status_code == 401


async def test_wrong_realm(client, member_headers):
    response = await client.get("/api/agent/stats", headers=member_headers)
    assert response.status_code == 401


async def test_expired_token(client, settings):
    issued_at = int(time.time() * 1000) - 600_000
    token = jwt.encode(
        {
            "sub": "testmember",
            "created": issued_at,
            "exp": int(time.time() * 1000) - 120_000,
        },
        settings.jwt_member_secret,
        algorithm=ALGORITHM,
    )
    response = await client.get(
        "/api/auth/me", headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 401


async def test_unknown_user_token(client, settings):
    from app.auth import create_token

    token = create_token("nobody", settings.jwt_member_secret)
    response = await client.get(
        "/api/auth/me", headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 401


async def test_create_token_matches_hutool_hs256(settings):
    """mall-security 的 Hutool JWTUtil 默认签发 HS256。"""
    from app.auth import create_token

    token = create_token("testmember", settings.jwt_member_secret)
    assert jwt.get_unverified_header(token)["alg"] == "HS256"


async def test_accepts_legacy_hs512_token(client, settings):
    """历史上用 HS512 签发的 Token 仍可登录。"""
    now = int(time.time() * 1000)
    token = jwt.encode(
        {"sub": "testmember", "created": now, "exp": now + 60_000},
        settings.jwt_member_secret,
        algorithm="HS512",
    )
    response = await client.get(
        "/api/auth/me", headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 200
    assert response.json()["username"] == "testmember"
