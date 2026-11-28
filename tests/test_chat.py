"""会员侧客服接口测试。"""

from __future__ import annotations

from app.auth import create_token


async def _create(client, headers, content=None):
    response = await client.post(
        "/api/chat/conversations", json={"content": content}, headers=headers
    )
    assert response.status_code == 200, response.text
    return response.json()


async def test_create_conversation_is_idempotent(client, member_headers):
    first = await _create(client, member_headers)
    second = await _create(client, member_headers)
    assert first["conversation"]["id"] == second["conversation"]["id"]
    assert first["conversation"]["status"] == "open"
    assert first["conversation"]["member_username"] == "testmember"

    listing = await client.get("/api/chat/conversations", headers=member_headers)
    assert listing.status_code == 200
    assert len(listing.json()) == 1


async def test_send_message_triggers_ai_order_reply(client, member_headers, seeded):
    detail = await _create(client, member_headers)
    conversation_id = detail["conversation"]["id"]

    response = await client.post(
        f"/api/chat/conversations/{conversation_id}/messages",
        json={"content": f"帮我查下订单 {seeded['order_sn']} 到哪了"},
        headers=member_headers,
    )
    assert response.status_code == 200, response.text

    # BackgroundTasks 在 ASGI 响应结束前执行完，直接刷新详情应能看到 AI 回复
    detail = await client.get(
        f"/api/chat/conversations/{conversation_id}", headers=member_headers
    )
    assert detail.status_code == 200
    messages = detail.json()["messages"]
    assert len(messages) >= 2
    ai_messages = [item for item in messages if item["sender_type"] == "ai"]
    assert ai_messages, messages
    assert seeded["order_sn"] in ai_messages[-1]["content"]
    assert "顺丰" in ai_messages[-1]["content"]


async def test_knowledge_fallback_reply(client, member_headers):
    detail = await _create(client, member_headers, "优惠券怎么使用？")
    conversation_id = detail["conversation"]["id"]
    detail = await client.get(
        f"/api/chat/conversations/{conversation_id}", headers=member_headers
    )
    messages = detail.json()["messages"]
    ai_messages = [item for item in messages if item["sender_type"] == "ai"]
    assert ai_messages
    assert "优惠券" in ai_messages[-1]["content"]


async def test_mark_read_and_close(client, member_headers):
    detail = await _create(client, member_headers, "你好")
    conversation_id = detail["conversation"]["id"]

    read = await client.post(
        f"/api/chat/conversations/{conversation_id}/read", headers=member_headers
    )
    assert read.status_code == 200
    assert read.json()["ok"] is True

    closed = await client.post(
        f"/api/chat/conversations/{conversation_id}/close", headers=member_headers
    )
    assert closed.status_code == 200
    assert closed.json()["status"] == "closed"

    # 关闭后不能继续发送
    rejected = await client.post(
        f"/api/chat/conversations/{conversation_id}/messages",
        json={"content": "还在吗"},
        headers=member_headers,
    )
    assert rejected.status_code == 400

    # 再次发起会创建新会话
    new_detail = await _create(client, member_headers)
    assert new_detail["conversation"]["id"] != conversation_id


async def test_member_orders(client, member_headers, seeded):
    response = await client.get("/api/chat/orders", headers=member_headers)
    assert response.status_code == 200
    orders = response.json()
    assert len(orders) == 1
    assert orders[0]["order_sn"] == seeded["order_sn"]
    assert orders[0]["status_text"] == "已发货"
    assert orders[0]["items"][0]["product_name"] == "测试商品"

    detail = await client.get(
        f"/api/chat/orders/{seeded['order_sn']}", headers=member_headers
    )
    assert detail.status_code == 200
    assert detail.json()["receiver_address"] == "广东省深圳市南山区科技园 1 号"


async def test_other_member_cannot_access(client, member_headers, settings, seeded):
    detail = await _create(client, member_headers)
    conversation_id = detail["conversation"]["id"]

    other_token = create_token("othermember", settings.jwt_member_secret)
    other_headers = {"Authorization": f"Bearer {other_token}"}
    response = await client.get(
        f"/api/chat/conversations/{conversation_id}", headers=other_headers
    )
    assert response.status_code in (403, 404)
    assert (
        await client.get(
            f"/api/chat/orders/{seeded['order_sn']}", headers=other_headers
        )
    ).status_code == 404
