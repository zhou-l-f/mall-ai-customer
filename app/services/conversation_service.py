"""会话与消息领域服务。"""

from __future__ import annotations

import random
from datetime import datetime, timedelta

from sqlalchemy import case, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Conversation, Message, now
from app.schemas import ConversationOut, MessageOut


class ConversationNotFound(Exception):
    pass


class ConversationClosed(Exception):
    pass


class ForbiddenConversation(Exception):
    pass


def _new_conversation_no() -> str:
    return f"CS{datetime.now():%Y%m%d%H%M%S}{random.randint(1000, 9999)}"


async def get_conversation(session: AsyncSession, conversation_id: int) -> Conversation:
    conv = await session.get(Conversation, conversation_id)
    if not conv:
        raise ConversationNotFound("会话不存在")
    return conv


async def get_member_conversation(
    session: AsyncSession, conversation_id: int, member_id: int
) -> Conversation:
    conv = await get_conversation(session, conversation_id)
    if conv.member_id != member_id:
        raise ForbiddenConversation("无权访问该会话")
    return conv


async def get_or_create_open_conversation(
    session: AsyncSession, member_id: int, member_username: str, nickname: str | None
) -> Conversation:
    conv = (
        await session.execute(
            select(Conversation)
            .where(Conversation.member_id == member_id, Conversation.status == "open")
            .order_by(Conversation.id.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if conv:
        return conv

    conv = Conversation(
        conversation_no=_new_conversation_no(),
        member_id=member_id,
        member_username=member_username,
        member_nickname=nickname or member_username,
        status="open",
        ai_enabled=True,
        unread_for_member=0,
        unread_for_agent=0,
        created_at=now(),
        updated_at=now(),
    )
    session.add(conv)
    await session.flush()
    return conv


async def add_message(
    session: AsyncSession,
    conversation: Conversation,
    *,
    sender_type: str,
    content: str,
    sender_id: int | None = None,
    sender_name: str | None = None,
    content_type: str = "text",
    extra: dict | None = None,
) -> Message:
    if conversation.status != "open" and sender_type == "member":
        raise ConversationClosed("会话已结束，请重新发起咨询")

    message = Message(
        conversation_id=conversation.id,
        sender_type=sender_type,
        sender_id=sender_id,
        sender_name=sender_name,
        content=content,
        content_type=content_type,
        extra=extra,
        created_at=now(),
    )
    session.add(message)

    preview = content or ""
    if content_type == "image" and not preview.startswith("[图片]"):
        preview = f"[图片] {preview}".strip()
    conversation.last_message = preview[:500]
    conversation.last_message_at = message.created_at
    conversation.updated_at = message.created_at
    if sender_type == "member":
        conversation.unread_for_agent = (conversation.unread_for_agent or 0) + 1
    elif sender_type in {"agent", "ai"}:
        conversation.unread_for_member = (conversation.unread_for_member or 0) + 1
    # 人工客服一旦回复，即视为接管，关闭该会话的 AI 自动回复
    if sender_type == "agent":
        conversation.ai_enabled = False

    await session.flush()
    return message


async def mark_read(session: AsyncSession, conversation: Conversation, reader: str) -> None:
    if reader == "member":
        conversation.unread_for_member = 0
    else:
        conversation.unread_for_agent = 0
    conversation.updated_at = now()
    await session.flush()


async def close_conversation(
    session: AsyncSession, conversation: Conversation, operator: str
) -> Conversation:
    if conversation.status == "open":
        conversation.status = "closed"
        conversation.closed_at = now()
        conversation.updated_at = now()
        await session.flush()
        await session.refresh(conversation)
    return conversation


async def claim_conversation(
    session: AsyncSession, conversation: Conversation, admin_id: int, admin_name: str
) -> Conversation:
    conversation.assignee_id = admin_id
    conversation.assignee_username = admin_name
    conversation.updated_at = now()
    await session.flush()
    return conversation


async def toggle_ai(
    session: AsyncSession, conversation: Conversation, enabled: bool
) -> Conversation:
    conversation.ai_enabled = enabled
    conversation.updated_at = now()
    await session.flush()
    return conversation


async def list_member_conversations(
    session: AsyncSession, member_id: int, limit: int = 20
) -> list[Conversation]:
    rows = (
        await session.execute(
            select(Conversation)
            .where(Conversation.member_id == member_id)
            .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
            .limit(limit)
        )
    ).scalars().all()
    return list(rows)


async def list_messages(
    session: AsyncSession,
    conversation_id: int,
    *,
    before_id: int | None = None,
    limit: int = 50,
) -> list[Message]:
    stmt = select(Message).where(Message.conversation_id == conversation_id)
    if before_id:
        stmt = stmt.where(Message.id < before_id)
    stmt = stmt.order_by(Message.id.desc()).limit(min(max(limit, 1), 200))
    rows = (await session.execute(stmt)).scalars().all()
    return list(reversed(rows))


async def list_agent_conversations(
    session: AsyncSession,
    *,
    status: str | None = None,
    keyword: str | None = None,
    assignee_username: str | None = None,
    page: int = 1,
    page_size: int = 20,
) -> tuple[list[Conversation], int]:
    conditions = []
    if status:
        conditions.append(Conversation.status == status)
    if assignee_username:
        conditions.append(Conversation.assignee_username == assignee_username)
    if keyword:
        like = f"%{keyword.strip()}%"
        conditions.append(
            or_(
                Conversation.member_username.like(like),
                Conversation.member_nickname.like(like),
                Conversation.conversation_no.like(like),
                Conversation.last_message.like(like),
            )
        )

    base = select(Conversation)
    count_stmt = select(func.count(Conversation.id))
    for cond in conditions:
        base = base.where(cond)
        count_stmt = count_stmt.where(cond)

    total = (await session.execute(count_stmt)).scalar_one()
    # 进行中的会话（open）排在已结束之前，再按最近消息倒序
    status_rank = case((Conversation.status == "open", 0), else_=1)
    rows = (
        await session.execute(
            base.order_by(
                status_rank.asc(),
                Conversation.last_message_at.desc(),
                Conversation.id.desc(),
            )
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
    ).scalars().all()
    return list(rows), int(total)


async def agent_stats(session: AsyncSession) -> dict:
    today_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    open_count = (
        await session.execute(
            select(func.count(Conversation.id)).where(Conversation.status == "open")
        )
    ).scalar_one()
    waiting_count = (
        await session.execute(
            select(func.count(Conversation.id)).where(
                Conversation.status == "open", Conversation.assignee_id.is_(None)
            )
        )
    ).scalar_one()
    closed_today = (
        await session.execute(
            select(func.count(Conversation.id)).where(
                Conversation.status == "closed",
                Conversation.closed_at >= today_start,
            )
        )
    ).scalar_one()
    unread = (
        await session.execute(
            select(func.coalesce(func.sum(Conversation.unread_for_agent), 0)).where(
                Conversation.status == "open"
            )
        )
    ).scalar_one()
    ai_today = (
        await session.execute(
            select(func.count(Message.id)).where(
                Message.sender_type == "ai", Message.created_at >= today_start
            )
        )
    ).scalar_one()
    return {
        "open_conversations": int(open_count or 0),
        "waiting_conversations": int(waiting_count or 0),
        "closed_today": int(closed_today or 0),
        "unread_messages": int(unread or 0),
        "ai_replies_today": int(ai_today or 0),
        "online_agents": 0,
    }


def conversation_out(conv: Conversation) -> ConversationOut:
    return ConversationOut.model_validate(conv)


def message_out(message: Message) -> MessageOut:
    return MessageOut.model_validate(message)


def message_preview(text: str, limit: int = 60) -> str:
    text = (text or "").replace("\n", " ").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"
