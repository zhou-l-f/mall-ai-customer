"""商户客服工作台接口测试。"""

from __future__ import annotations

from app.auth import create_token


async def _member_conversation(client, member_headers, content="你好，我想咨询一下"):
    response = await client.post(
        "/api/chat/conversations", json={"content": content}, headers=member_headers
    )
    assert response.status_code == 200, response.text
    return response.json()["conversation"]


async def test_conversation_workbench_flow(
    client, member_headers, admin_headers, seeded
):
    conv = await _member_conversation(client, member_headers)
    conversation_id = conv["id"]

    listing = await client.get("/api/agent/conversations", headers=admin_headers)
    assert listing.status_code == 200, listing.text
    body = listing.json()
    assert body["total"] == 1
    assert body["items"][0]["id"] == conversation_id
    assert body["items"][0]["member_nickname"] == "测试会员"

    stats = await client.get("/api/agent/stats", headers=admin_headers)
    assert stats.status_code == 200
    assert stats.json()["open_conversations"] == 1

    claimed = await client.post(
        f"/api/agent/conversations/{conversation_id}/claim", headers=admin_headers
    )
    assert claimed.status_code == 200
    assert claimed.json()["assignee_username"] == "admin"

    read = await client.post(
        f"/api/agent/conversations/{conversation_id}/read", headers=admin_headers
    )
    assert read.status_code == 200

    reply = await client.post(
        f"/api/agent/conversations/{conversation_id}/messages",
        json={"content": "你好，请问有什么可以帮你？"},
        headers=admin_headers,
    )
    assert reply.status_code == 200, reply.text
    assert reply.json()["sender_type"] == "agent"

    detail = await client.get(
        f"/api/chat/conversations/{conversation_id}", headers=member_headers
    )
    assert detail.status_code == 200
    assert detail.json()["conversation"]["ai_enabled"] is False
    assert detail.json()["messages"][-1]["sender_type"] == "agent"


async def test_ai_toggle_and_manual_reply(
    client, member_headers, admin_headers, seeded
):
    conv = await _member_conversation(client, member_headers)
    conversation_id = conv["id"]

    disabled = await client.post(
        f"/api/agent/conversations/{conversation_id}/ai-toggle",
        json={"enabled": False},
        headers=admin_headers,
    )
    assert disabled.status_code == 200
    assert disabled.json()["ai_enabled"] is False

    rejected = await client.post(
        f"/api/agent/conversations/{conversation_id}/ai-reply", headers=admin_headers
    )
    assert rejected.status_code == 400

    enabled = await client.post(
        f"/api/agent/conversations/{conversation_id}/ai-toggle",
        json={"enabled": True},
        headers=admin_headers,
    )
    assert enabled.json()["ai_enabled"] is True

    await client.post(
        f"/api/chat/conversations/{conversation_id}/messages",
        json={"content": "退货怎么操作？"},
        headers=member_headers,
    )
    triggered = await client.post(
        f"/api/agent/conversations/{conversation_id}/ai-reply", headers=admin_headers
    )
    assert triggered.status_code == 200
    assert triggered.json()["scheduled"] is True

    detail = await client.get(
        f"/api/chat/conversations/{conversation_id}", headers=member_headers
    )
    messages = detail.json()["messages"]
    assert messages[-1]["sender_type"] == "ai"
    assert "退货" in messages[-1]["content"]


async def test_close_and_filters(client, member_headers, admin_headers, seeded):
    first = await _member_conversation(client, member_headers)
    await client.post(
        f"/api/agent/conversations/{first['id']}/close", headers=admin_headers
    )
    second = await _member_conversation(client, member_headers, "新问题")

    open_list = await client.get(
        "/api/agent/conversations?status=open", headers=admin_headers
    )
    assert [item["id"] for item in open_list.json()["items"]] == [second["id"]]

    closed_list = await client.get(
        "/api/agent/conversations?status=closed", headers=admin_headers
    )
    assert [item["id"] for item in closed_list.json()["items"]] == [first["id"]]

    mine = await client.get(
        "/api/agent/conversations?assignee=me", headers=admin_headers
    )
    assert mine.status_code == 200


async def test_knowledge_crud(client, admin_headers):
    listing = await client.get("/api/agent/knowledge", headers=admin_headers)
    assert listing.status_code == 200
    initial_total = listing.json()["total"]
    assert initial_total >= 10

    created = await client.post(
        "/api/agent/knowledge",
        json={
            "title": "测试条目",
            "category": "测试",
            "question": "如何测试知识库？",
            "answer": "使用 pytest 运行测试。",
            "keywords": "pytest,测试",
            "priority": 5,
        },
        headers=admin_headers,
    )
    assert created.status_code == 200, created.text
    knowledge_id = created.json()["id"]

    updated = await client.put(
        f"/api/agent/knowledge/{knowledge_id}",
        json={"answer": "使用 pytest -q 运行测试。", "enabled": False},
        headers=admin_headers,
    )
    assert updated.status_code == 200
    assert updated.json()["answer"] == "使用 pytest -q 运行测试。"
    assert updated.json()["enabled"] is False

    filtered = await client.get(
        "/api/agent/knowledge?keyword=pytest&enabled=false", headers=admin_headers
    )
    assert filtered.json()["total"] == 1

    deleted = await client.delete(
        f"/api/agent/knowledge/{knowledge_id}", headers=admin_headers
    )
    assert deleted.status_code == 200
    assert deleted.json()["ok"] is True


async def test_agent_orders(client, admin_headers, seeded):
    response = await client.get(
        f"/api/agent/orders?keyword={seeded['order_sn']}", headers=admin_headers
    )
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    assert body["items"][0]["order_sn"] == seeded["order_sn"]

    detail = await client.get(
        f"/api/agent/orders/{seeded['order_sn']}", headers=admin_headers
    )
    assert detail.status_code == 200
    assert detail.json()["delivery_sn"] == "SF1234567890"

    missing = await client.get("/api/agent/orders/SK0000000000", headers=admin_headers)
    assert missing.status_code == 404


async def test_member_cannot_use_agent_api(client, member_headers):
    response = await client.get("/api/agent/conversations", headers=member_headers)
    assert response.status_code == 401
