"""会员侧客服 API。"""

from __future__ import annotations

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import Principal, get_member
from app.db import get_session
from app.schemas import (
    ConversationCreate,
    ConversationDetail,
    ConversationOut,
    MessageCreate,
    MessageOut,
    OrderOut,
    UploadOut,
)
from app.services import conversation_service, order_service, storage_service
from app.services.ai_reply import run_ai_reply
from app.ws_manager import manager

router = APIRouter(prefix="/api/chat", tags=["chat-member"])


def _detail(conv, messages, member=None) -> ConversationDetail:
    return ConversationDetail(
        conversation=ConversationOut.model_validate(conv),
        messages=[MessageOut.model_validate(item) for item in messages],
        member=member,
    )


@router.get("/conversations", response_model=list[ConversationOut], summary="我的会话列表")
async def list_conversations(
    principal: Principal = Depends(get_member),
    session: AsyncSession = Depends(get_session),
):
    rows = await conversation_service.list_member_conversations(session, principal.id)
    return [ConversationOut.model_validate(row) for row in rows]


@router.post("/conversations", response_model=ConversationDetail, summary="发起/继续咨询")
async def create_conversation(
    payload: ConversationCreate,
    request: Request,
    background: BackgroundTasks,
    principal: Principal = Depends(get_member),
    session: AsyncSession = Depends(get_session),
):
    conv = await conversation_service.get_or_create_open_conversation(
        session, principal.id, principal.username, principal.nickname
    )
    messages = []
    if payload.content:
        message = await conversation_service.add_message(
            session,
            conv,
            sender_type="member",
            sender_id=principal.id,
            sender_name=principal.display_name,
            content=payload.content,
        )
        messages.append(message)
    await session.commit()

    if messages:
        await manager.publish_message(
            conversation_id=conv.id,
            member_id=conv.member_id,
            message=MessageOut.model_validate(messages[0]),
            conversation=ConversationOut.model_validate(conv),
        )
        if conv.ai_enabled:
            background.add_task(run_ai_reply, request.app, conv.id, messages[0].id)

    return _detail(conv, messages)


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationDetail,
    summary="会话详情与消息",
)
async def get_conversation(
    conversation_id: int,
    before_id: int | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    principal: Principal = Depends(get_member),
    session: AsyncSession = Depends(get_session),
):
    conv = await conversation_service.get_member_conversation(
        session, conversation_id, principal.id
    )
    messages = await conversation_service.list_messages(
        session, conversation_id, before_id=before_id, limit=limit
    )
    member = await order_service.get_member(session, conv.member_id)
    return _detail(conv, messages, member)


@router.post(
    "/conversations/{conversation_id}/messages",
    response_model=MessageOut,
    summary="发送消息",
)
async def send_message(
    conversation_id: int,
    payload: MessageCreate,
    request: Request,
    background: BackgroundTasks,
    principal: Principal = Depends(get_member),
    session: AsyncSession = Depends(get_session),
):
    settings = request.app.state.settings
    conv = await conversation_service.get_member_conversation(
        session, conversation_id, principal.id
    )
    if conv.status != "open":
        raise HTTPException(status_code=400, detail="会话已结束，请重新发起咨询")

    extra = dict(payload.extra or {})
    content = payload.content
    if payload.content_type == "image":
        url = str(extra.get("url") or "").strip()
        if not storage_service.is_managed_url(settings, url):
            raise HTTPException(status_code=400, detail="图片地址无效，请重新上传")
        extra["url"] = url
        content = content or "[图片]"

    message = await conversation_service.add_message(
        session,
        conv,
        sender_type="member",
        sender_id=principal.id,
        sender_name=principal.display_name,
        content=content,
        content_type=payload.content_type,
        extra=extra or None,
    )
    await session.commit()
    await manager.publish_message(
        conversation_id=conv.id,
        member_id=conv.member_id,
        message=MessageOut.model_validate(message),
        conversation=ConversationOut.model_validate(conv),
    )
    if conv.ai_enabled:
        background.add_task(run_ai_reply, request.app, conv.id, message.id)
    return MessageOut.model_validate(message)


@router.post("/uploads", response_model=UploadOut, summary="上传聊天图片")
async def upload_chat_image(
    request: Request,
    file: UploadFile = File(...),
    principal: Principal = Depends(get_member),
):
    settings = request.app.state.settings
    content_type = (file.content_type or "").split(";")[0].strip().lower()
    if content_type == "image/jpg":
        content_type = "image/jpeg"
    if content_type not in settings.allowed_image_type_set:
        raise HTTPException(
            status_code=400,
            detail="仅支持 JPG/PNG/WEBP/GIF 图片",
        )

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="图片内容为空")
    max_bytes = settings.image_upload_max_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"图片不能超过 {settings.image_upload_max_mb}MB",
        )

    saved = await storage_service.save_image(
        settings,
        data,
        content_type,
        public_base_url=str(request.base_url),
    )
    return UploadOut(**saved)


@router.post("/conversations/{conversation_id}/read", summary="标记已读")
async def mark_read(
    conversation_id: int,
    principal: Principal = Depends(get_member),
    session: AsyncSession = Depends(get_session),
):
    conv = await conversation_service.get_member_conversation(
        session, conversation_id, principal.id
    )
    await conversation_service.mark_read(session, conv, "member")
    await session.commit()
    return {"ok": True}


@router.post(
    "/conversations/{conversation_id}/close",
    response_model=ConversationOut,
    summary="结束会话",
)
async def close_conversation(
    conversation_id: int,
    principal: Principal = Depends(get_member),
    session: AsyncSession = Depends(get_session),
):
    conv = await conversation_service.get_member_conversation(
        session, conversation_id, principal.id
    )
    await conversation_service.close_conversation(session, conv, f"member:{principal.id}")
    await session.commit()
    await manager.publish_conversation(ConversationOut.model_validate(conv), "conversation_closed")
    return ConversationOut.model_validate(conv)


@router.get("/orders", response_model=list[OrderOut], summary="我的最近订单")
async def my_orders(
    limit: int = Query(default=5, ge=1, le=20),
    principal: Principal = Depends(get_member),
    session: AsyncSession = Depends(get_session),
):
    return await order_service.list_member_orders(session, principal.id, limit=limit)


@router.get("/orders/{order_sn}", response_model=OrderOut, summary="按订单号查询我的订单")
async def my_order_detail(
    order_sn: str,
    principal: Principal = Depends(get_member),
    session: AsyncSession = Depends(get_session),
):
    order = await order_service.find_member_order(session, principal.id, order_sn)
    if not order:
        raise HTTPException(status_code=404, detail="订单不存在")
    return order
