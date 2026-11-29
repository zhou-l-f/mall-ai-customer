"""商户/客服侧 API。"""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import Principal, get_cs_agent
from app.db import get_session
from app.schemas import (
    AgentStats,
    AiReplyResult,
    AiToggle,
    ConversationDetail,
    ConversationOut,
    KnowledgeCreate,
    KnowledgeOut,
    KnowledgeUpdate,
    MessageCreate,
    MessageOut,
    OrderOut,
)
from app.services import conversation_service, knowledge_service, order_service
from app.services.ai_reply import run_ai_reply
from app.ws_manager import manager

router = APIRouter(prefix="/api/agent", tags=["chat-agent"])


@router.get("/stats", response_model=AgentStats, summary="客服工作台统计")
async def stats(
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
):
    return AgentStats(**await conversation_service.agent_stats(session))


@router.get("/conversations", summary="会话列表（客服工作台）")
async def list_conversations(
    status: str | None = Query(default=None, pattern="^(open|closed)$"),
    keyword: str | None = Query(default=None, max_length=64),
    assignee: str | None = Query(default=None, description="me 或客服用户名"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
):
    assignee_username = principal.username if assignee == "me" else assignee
    rows, total = await conversation_service.list_agent_conversations(
        session,
        status=status,
        keyword=keyword,
        assignee_username=assignee_username,
        page=page,
        page_size=page_size,
    )
    return {
        "items": [ConversationOut.model_validate(row) for row in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
    }


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationDetail,
    summary="会话详情",
)
async def get_conversation(
    conversation_id: int,
    before_id: int | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
):
    conv = await conversation_service.get_conversation(session, conversation_id)
    messages = await conversation_service.list_messages(
        session, conversation_id, before_id=before_id, limit=limit
    )
    member = await order_service.get_member(session, conv.member_id)
    return ConversationDetail(
        conversation=ConversationOut.model_validate(conv),
        messages=[MessageOut.model_validate(item) for item in messages],
        member=member,
    )


@router.get(
    "/conversations/{conversation_id}/messages",
    response_model=list[MessageOut],
    summary="会话消息分页",
)
async def list_messages(
    conversation_id: int,
    before_id: int | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
):
    await conversation_service.get_conversation(session, conversation_id)
    rows = await conversation_service.list_messages(
        session, conversation_id, before_id=before_id, limit=limit
    )
    return [MessageOut.model_validate(item) for item in rows]


@router.post(
    "/conversations/{conversation_id}/read",
    summary="客服标记会话已读",
)
async def mark_read(
    conversation_id: int,
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
):
    conv = await conversation_service.get_conversation(session, conversation_id)
    await conversation_service.mark_read(session, conv, "agent")
    await session.commit()
    return {"ok": True}


@router.post(
    "/conversations/{conversation_id}/claim",
    response_model=ConversationOut,
    summary="认领会话",
)
async def claim(
    conversation_id: int,
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
):
    conv = await conversation_service.get_conversation(session, conversation_id)
    await conversation_service.claim_conversation(
        session, conv, principal.id, principal.username
    )
    await session.commit()
    payload = ConversationOut.model_validate(conv)
    await manager.publish_conversation(payload, "conversation_claimed")
    return payload


@router.post(
    "/conversations/{conversation_id}/messages",
    response_model=MessageOut,
    summary="客服回复消息",
)
async def reply(
    conversation_id: int,
    payload: MessageCreate,
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
):
    conv = await conversation_service.get_conversation(session, conversation_id)
    if conv.status != "open":
        raise HTTPException(status_code=400, detail="会话已结束")
    message = await conversation_service.add_message(
        session,
        conv,
        sender_type="agent",
        sender_id=principal.id,
        sender_name=principal.display_name,
        content=payload.content,
    )
    if conv.assignee_id is None:
        await conversation_service.claim_conversation(
            session, conv, principal.id, principal.username
        )
    await session.commit()
    await manager.publish_message(
        conversation_id=conv.id,
        member_id=conv.member_id,
        message=MessageOut.model_validate(message),
        conversation=ConversationOut.model_validate(conv),
    )
    return MessageOut.model_validate(message)


@router.post(
    "/conversations/{conversation_id}/close",
    response_model=ConversationOut,
    summary="结束会话",
)
async def close(
    conversation_id: int,
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
):
    conv = await conversation_service.get_conversation(session, conversation_id)
    await conversation_service.close_conversation(session, conv, f"admin:{principal.id}")
    await session.commit()
    payload = ConversationOut.model_validate(conv)
    await manager.publish_conversation(payload, "conversation_closed")
    return payload


@router.post(
    "/conversations/{conversation_id}/ai-toggle",
    response_model=ConversationOut,
    summary="开关 AI 自动回复",
)
async def ai_toggle(
    conversation_id: int,
    payload: AiToggle,
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
):
    conv = await conversation_service.get_conversation(session, conversation_id)
    await conversation_service.toggle_ai(session, conv, payload.enabled)
    await session.commit()
    result = ConversationOut.model_validate(conv)
    await manager.publish_conversation(result, "conversation_ai_toggle")
    return result


@router.post(
    "/conversations/{conversation_id}/ai-reply",
    summary="手动触发一次 AI 回复",
)
async def trigger_ai_reply(
    conversation_id: int,
    request: Request,
    background: BackgroundTasks,
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
):
    conv = await conversation_service.get_conversation(session, conversation_id)
    if conv.status != "open":
        raise HTTPException(status_code=400, detail="会话已结束")
    if not conv.ai_enabled:
        raise HTTPException(status_code=400, detail="该会话已关闭 AI 自动回复")
    background.add_task(run_ai_reply, request.app, conv.id, None)
    return {"scheduled": True, "conversation_id": conv.id}


# ----------------------------------------------------------------------
# 订单（客服代查）
# ----------------------------------------------------------------------
@router.get("/orders", summary="订单检索")
async def search_orders(
    keyword: str | None = Query(default=None, max_length=64),
    status: int | None = Query(default=None, ge=0, le=5),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=50),
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
):
    rows, total = await order_service.search_orders(
        session, keyword=keyword, status=status, page=page, page_size=page_size
    )
    return {"items": rows, "total": total, "page": page, "page_size": page_size}


@router.get("/orders/{order_sn}", response_model=OrderOut, summary="订单详情")
async def order_detail(
    order_sn: str,
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
):
    order = await order_service.find_order_by_sn(session, order_sn)
    if not order:
        raise HTTPException(status_code=404, detail="订单不存在")
    return order


# ----------------------------------------------------------------------
# 知识库
# ----------------------------------------------------------------------
@router.get("/knowledge", summary="知识库列表")
async def list_knowledge(
    keyword: str | None = Query(default=None, max_length=64),
    category: str | None = Query(default=None, max_length=64),
    enabled: bool | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
):
    rows, total = await knowledge_service.list_knowledge(
        session,
        keyword=keyword,
        category=category,
        enabled=enabled,
        page=page,
        page_size=page_size,
    )
    return {
        "items": [KnowledgeOut.model_validate(row) for row in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
    }


@router.post("/knowledge", response_model=KnowledgeOut, summary="新增知识")
async def create_knowledge(
    payload: KnowledgeCreate,
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
):
    entry = await knowledge_service.create_knowledge(session, payload)
    await session.commit()
    return KnowledgeOut.model_validate(entry)


@router.put("/knowledge/{knowledge_id}", response_model=KnowledgeOut, summary="更新知识")
async def update_knowledge(
    knowledge_id: int,
    payload: KnowledgeUpdate,
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
):
    entry = await knowledge_service.get_knowledge(session, knowledge_id)
    if not entry:
        raise HTTPException(status_code=404, detail="知识不存在")
    await knowledge_service.update_knowledge(session, entry, payload)
    await session.commit()
    return KnowledgeOut.model_validate(entry)


@router.delete("/knowledge/{knowledge_id}", summary="删除知识")
async def delete_knowledge(
    knowledge_id: int,
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
):
    entry = await knowledge_service.get_knowledge(session, knowledge_id)
    if not entry:
        raise HTTPException(status_code=404, detail="知识不存在")
    await knowledge_service.delete_knowledge(session, entry)
    await session.commit()
    return {"ok": True}


@router.post("/knowledge/seed", summary="写入默认知识库")
async def seed_knowledge(
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
):
    count = await knowledge_service.seed_default_knowledge(session)
    await session.commit()
    return {"created": count}
