"""智能客服回复编排：加载上下文、调用 LangGraph、记录运行日志。"""

from __future__ import annotations

import logging

from sqlalchemy.ext.asyncio import AsyncSession

from app.models import AiRun, Conversation, Message
from app.schemas import AiReplyResult, ConversationOut, MessageOut
from app.services import conversation_service
from app.services.agent_graph import CustomerServiceWorkflow
from app.services.concurrency import conversation_locks

logger = logging.getLogger(__name__)

ROLE_NAMES = {"member": "用户", "agent": "人工客服", "ai": "智能客服", "system": "系统"}


async def _last_message(session: AsyncSession, conversation_id: int) -> Message | None:
    messages = await conversation_service.list_messages(session, conversation_id, limit=1)
    return messages[-1] if messages else None


async def run_ai_reply(app, conversation_id: int, trigger_message_id: int | None = None):
    """同一会话的 AI 任务串行执行。

    用户连续发消息时，后到的任务排队等待，避免同一 thread 并发写 checkpoint、
    也避免后发的消息被先发的回复覆盖。
    """
    async with conversation_locks.hold(str(conversation_id)):
        return await _run_ai_reply(app, conversation_id, trigger_message_id)


async def _run_ai_reply(app, conversation_id: int, trigger_message_id: int | None = None):
    """为会话生成一条 AI 回复。

    幂等保护：仅当最后一条消息来自会员，且就是触发消息时才回复，
    避免 BackgroundTasks 重复触发或人工已回复后 AI 继续插话。
    """
    settings = app.state.settings
    sessionmaker = app.state.sessionmaker
    workflow: CustomerServiceWorkflow = app.state.workflow
    manager = getattr(app.state, "ws_manager", None)

    async with sessionmaker() as session:
        conv: Conversation | None = await session.get(Conversation, conversation_id)
        if conv is None:
            return None
        if conv.status != "open" or not conv.ai_enabled:
            return None

        last = await _last_message(session, conversation_id)
        if last is None or last.sender_type != "member":
            return None
        if trigger_message_id is not None and last.id != trigger_message_id:
            return None

        history_rows = await conversation_service.list_messages(
            session, conversation_id, limit=settings.ai_max_history * 2 + 1
        )
        history = [
            {
                "role": ROLE_NAMES.get(item.sender_type, item.sender_type),
                "content": item.content,
            }
            for item in history_rows
            if item.id != last.id
        ][-settings.ai_max_history:]

        try:
            state = await workflow.invoke(
                session=session,
                conversation=conv,
                question=last.content,
                history=history,
                manager=manager,
                message_id=last.id,
            )
        except Exception as exc:  # noqa: BLE001 - 兜底，避免用户消息无人应答
            logger.exception("AI 工作流执行失败 conversation_id=%s", conversation_id)
            await session.rollback()
            try:
                conv = await session.get(Conversation, conversation_id)
                if conv and conv.status == "open":
                    fallback = await conversation_service.add_message(
                        session,
                        conv,
                        sender_type="ai",
                        sender_id=0,
                        sender_name="智能客服",
                        content="抱歉，智能客服暂时开小差了，已为你记录转人工请求，请稍等。",
                        extra={"intent": "error", "handoff": True, "error": str(exc)[:500]},
                    )
                    await session.commit()
                    if manager is not None:
                        await manager.publish_message(
                            conversation_id=conv.id,
                            member_id=conv.member_id,
                            message=MessageOut.model_validate(fallback),
                            conversation=ConversationOut.model_validate(conv),
                        )
                    session.add(
                        AiRun(
                            conversation_id=conversation_id,
                            member_id=conv.member_id,
                            message_id=fallback.id,
                            intent="error",
                            action="error",
                            success=False,
                            error=str(exc)[:1000],
                        )
                    )
                    await session.commit()
            except Exception:  # noqa: BLE001
                logger.exception("AI 失败兜底处理也失败 conversation_id=%s", conversation_id)
                await session.rollback()
            return None

        # 图在“等待图片证据”处中断：先回复用户，等下一次发言再从断点恢复
        if state.get("interrupted"):
            payload = state.get("interrupt_payload") or {}
            reply = str(payload.get("reply") or "请先上传商品实物照片，我再继续帮你核实。")
            conv = await session.get(Conversation, conversation_id)
            if conv is None or conv.status != "open":
                return None
            message = await conversation_service.add_message(
                session,
                conv,
                sender_type="ai",
                sender_id=0,
                sender_name="智能客服",
                content=reply,
                extra={
                    "trace_id": state.get("trace_id"),
                    "intent": state.get("intent"),
                    "action": "evidence_required",
                    "confidence": 0.6,
                    "handoff": False,
                    "evidence_required": True,
                    "issue_type": payload.get("issue_type"),
                },
            )
            await session.commit()
            if manager is not None:
                try:
                    await manager.publish_message(
                        conversation_id=conv.id,
                        member_id=conv.member_id,
                        message=MessageOut.model_validate(message),
                        conversation=ConversationOut.model_validate(conv),
                    )
                except Exception:  # noqa: BLE001
                    logger.exception("WebSocket 推送“等待图片证据”消息失败")
            session.add(
                AiRun(
                    trace_id=state.get("trace_id"),
                    conversation_id=conversation_id,
                    member_id=conv.member_id,
                    message_id=message.id,
                    intent=state.get("intent"),
                    action="evidence_required",
                    confidence=0.6,
                    reply=reply,
                    tool_calls=state.get("tool_calls") or [],
                    model=state.get("model"),
                    normalized=state.get("normalized"),
                    trace=state.get("trace"),
                    guardrail_flags=state.get("guardrail_flags") or [],
                    latency_ms=state.get("latency_ms"),
                    success=True,
                )
            )
            await session.commit()
            return AiReplyResult(
                conversation_id=conversation_id,
                message=MessageOut.model_validate(message),
                intent=state.get("intent", "other"),
                action="evidence_required",
                confidence=0.6,
                should_handoff=False,
                latency_ms=state.get("latency_ms"),
            )

        run = AiRun(
            trace_id=state.get("trace_id"),
            conversation_id=conversation_id,
            member_id=conv.member_id,
            message_id=state.get("message_id_out"),
            intent=state.get("intent"),
            action=state.get("action"),
            confidence=state.get("confidence"),
            reply=state.get("reply"),
            tool_calls=state.get("tool_calls") or [],
            model=state.get("model"),
            user_feedback=state.get("user_feedback"),
            normalized=state.get("normalized"),
            trace=state.get("trace"),
            token_usage=state.get("token_usage") or {},
            guardrail_flags=state.get("guardrail_flags") or [],
            latency_ms=state.get("latency_ms"),
            success=True,
        )
        session.add(run)
        await session.commit()

        ai_message = None
        if state.get("message_id_out"):
            row = await session.get(Message, state["message_id_out"])
            if row is not None:
                ai_message = MessageOut.model_validate(row)

        return AiReplyResult(
            conversation_id=conversation_id,
            message=ai_message,
            intent=state.get("intent", "other"),
            action=state.get("action"),
            confidence=float(state.get("confidence") or 0),
            should_handoff=bool(state.get("should_handoff")),
            latency_ms=state.get("latency_ms"),
        )
