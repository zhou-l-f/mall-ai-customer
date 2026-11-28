"""意图识别、知识库检索与 AI 回复编排测试。"""

from __future__ import annotations

from unittest.mock import AsyncMock

from sqlalchemy import select

from app.models import AiRun
from app.services import conversation_service
from app.services.ai_reply import run_ai_reply
from app.services.ai_service import classify_intent, extract_order_sn
from app.services.knowledge_service import score_entry, search_knowledge


def test_classify_intent():
    cases = {
        "我要转人工": "human",
        "订单到哪了": "order",
        "帮我查下订单 SK20261129000000000001": "order",
        "怎么退货": "after_sale",
        "优惠券怎么用": "coupon",
        "我要开发票": "invoice",
        "怎么修改收货地址": "address",
        "积分怎么获得": "member",
        "你们几点上班": "other",
    }
    for question, expected in cases.items():
        assert classify_intent(question) == expected, question


def test_extract_order_sn():
    assert extract_order_sn("订单 SK20261129000000000001 到哪了") == "SK20261129000000000001"
    assert extract_order_sn("订单号：SK123456789012") == "SK123456789012"
    # mall 实际订单号是 18 位数字（无 SK 前缀）
    assert extract_order_sn("订单 202301100100000003 到哪了") == "202301100100000003"
    assert extract_order_sn("没有订单号") is None


async def test_knowledge_search(session):
    hits = await search_knowledge(session, "优惠券怎么使用", limit=3, threshold=3.0)
    assert hits
    assert "优惠券" in hits[0][0].title or "优惠券" in hits[0][0].answer
    assert hits[0][1] >= 3.0


def test_score_entry():
    class Entry:
        id = 1
        title = "退货政策"
        question = "如何退货"
        answer = "七天无理由退货"
        keywords = "退货,退款"
        priority = 0

    score = score_entry("我想退货", Entry())
    assert score > 0


async def test_run_ai_reply_is_idempotent(app, seeded):
    async with app.state.sessionmaker() as session:
        conv = await conversation_service.get_or_create_open_conversation(
            session, 1, "testmember", "测试会员"
        )
        message = await conversation_service.add_message(
            session, conv, sender_type="member", sender_id=1, sender_name="测试会员",
            content="优惠券怎么用？",
        )
        await session.commit()
        conversation_id, message_id = conv.id, message.id

    result = await run_ai_reply(app, conversation_id, message_id)
    assert result is not None
    assert result.message is not None
    assert result.should_handoff is False

    # 最后一条已经是 AI 消息，重复触发不再回复
    again = await run_ai_reply(app, conversation_id, message_id)
    assert again is None

    async with app.state.sessionmaker() as session:
        messages = await conversation_service.list_messages(session, conversation_id)
    assert [item.sender_type for item in messages] == ["member", "ai"]


async def test_run_ai_reply_skips_when_disabled(app, seeded):
    async with app.state.sessionmaker() as session:
        conv = await conversation_service.get_or_create_open_conversation(
            session, 1, "testmember", "测试会员"
        )
        conv.ai_enabled = False
        message = await conversation_service.add_message(
            session, conv, sender_type="member", sender_id=1, sender_name="测试会员",
            content="你好",
        )
        await session.commit()
        conversation_id, message_id = conv.id, message.id

    assert await run_ai_reply(app, conversation_id, message_id) is None
    async with app.state.sessionmaker() as session:
        messages = await conversation_service.list_messages(session, conversation_id)
    assert [item.sender_type for item in messages] == ["member"]


async def test_run_ai_reply_failure_fallback(app, seeded, monkeypatch):
    async with app.state.sessionmaker() as session:
        conv = await conversation_service.get_or_create_open_conversation(
            session, 1, "testmember", "测试会员"
        )
        message = await conversation_service.add_message(
            session, conv, sender_type="member", sender_id=1, sender_name="测试会员",
            content="帮我查订单",
        )
        await session.commit()
        conversation_id, message_id = conv.id, message.id

    monkeypatch.setattr(
        app.state.workflow, "invoke", AsyncMock(side_effect=RuntimeError("llm down"))
    )
    result = await run_ai_reply(app, conversation_id, message_id)
    assert result is None

    async with app.state.sessionmaker() as session:
        messages = await conversation_service.list_messages(session, conversation_id)
        runs = await session.execute(
            select(AiRun).where(AiRun.conversation_id == conversation_id)
        )
        run_rows = runs.scalars().all()
    assert messages[-1].sender_type == "ai"
    assert "开小差" in messages[-1].content
    assert len(run_rows) == 1
    assert run_rows[0].success is False
