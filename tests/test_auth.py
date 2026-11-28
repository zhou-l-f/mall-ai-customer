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
