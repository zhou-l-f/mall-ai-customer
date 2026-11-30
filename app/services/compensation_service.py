"""补偿性退款协助申请。

边界：
- AI 只创建 pending_agent_review 草稿，不调用支付/退款接口；
- 客服人工修改 final_type/final_amount 后才能 approved；
- 部分补偿金额受配置上限约束，且不得超过订单实付；
- 全额退货退款只允许在订单未关闭且已付款时提出，金额为实付金额。

本模块同时被 HTTP MCP 工具和客服 REST API 复用。
"""

from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import CompensationRequest, now
from app.schemas import CompensationReview
from app.services import order_service

PROPOSED_TYPES = ("partial_refund", "full_refund_return", "replacement", "none")
ISSUE_TYPES = (
    "quality",
    "damage",
    "wrong_item",
    "missing_part",
    "logistics",
    "refund",
    "other",
)

_ISSUE_LABEL = {
    "quality": "商品质量问题",
    "damage": "运输破损",
    "wrong_item": "错发/漏发",
    "missing_part": "缺少配件",
    "logistics": "物流异常",
    "refund": "退款售后",
    "other": "其他问题",
}

POLICY_TEXT = {
    "quality": "质量问题：签收后 7 天内可申请退货退款；可先提供部分补偿（不超过实付金额且不超过配置上限），需客服审核。",
    "damage": "运输破损：建议优先补发或部分补偿；破损严重可全额退货退款，需提供照片等证据并由客服确认。",
    "wrong_item": "错发/漏发：优先补发正确商品；无法补发时可退货退款，需客服确认。",
    "missing_part": "缺少配件：优先补发配件；多次缺件可协商部分补偿。",
    "logistics": "物流异常：先核实物流轨迹；丢件可补发或退款，需客服确认。",
    "refund": "退货退款：按七天无理由/质量问题流程处理，AI 仅生成协助申请，最终由客服审核。",
    "other": "其他售后问题：由客服进一步核实，AI 不直接承诺赔付。",
}


def mask_pii(text: str | None) -> str:
    if not text:
        return ""
    text = re.sub(r"(?<!\d)1[3-9]\d{9}(?!\d)", "1**********", text)
    text = re.sub(r"(?<!\d)\d{17}[\dXx](?!\d)", "******************", text)
    return text


CENT = Decimal("0.01")


def _to_decimal(value: Any) -> Decimal | None:
    """金额统一转换为两位小数的 Decimal，避免浮点误差。"""
    if value is None:
        return None
    if isinstance(value, Decimal):
        return value.quantize(CENT, rounding=ROUND_HALF_UP)
    return Decimal(str(value)).quantize(CENT, rounding=ROUND_HALF_UP)


def _money(value: Any) -> float | None:
    amount = _to_decimal(value)
    return float(amount) if amount is not None else None


def policy_text(issue_type: str) -> str:
    return POLICY_TEXT.get(issue_type, POLICY_TEXT["other"])


async def order_snapshot(
    session: AsyncSession, order_sn: str, member_id: int | None = None
) -> dict[str, Any] | None:
    order = await order_service.find_order_by_sn(session, order_sn)
    if not order:
        return None
    if member_id is not None and order.member_id != member_id:
        return None
    return {
        "order_sn": order.order_sn,
        "status": order.status,
        "status_text": order.status_text,
        "pay_amount": order.pay_amount,
        "total_amount": order.total_amount,
        "pay_type_text": order.pay_type_text,
        "create_time": order.create_time.isoformat() if order.create_time else None,
        "delivery_company": order.delivery_company,
        "delivery_sn": order.delivery_sn,
        "items": [
            {
                "product_name": item.product_name,
                "quantity": item.product_quantity,
                "price": item.product_price,
                "attr": item.product_attr,
            }
            for item in order.items
        ],
        # 给 AI 的订单快照不返回完整手机号和详细地址
        "receiver_city": (order.receiver_address or "")[:20],
        "member_id": order.member_id,
    }


async def create_request(
    session: AsyncSession,
    *,
    settings,
    trace_id: str | None,
    conversation_id: int,
    message_id: int | None,
    member_id: int,
    order_sn: str | None,
    issue_type: str,
    issue_summary: str,
    evidence: str | None,
    confidence: float,
    proposed_type: str,
    proposed_amount: float | None,
    reason: str | None,
    risk_flags: list[str] | None = None,
) -> CompensationRequest:
    """校验并创建待客服审核的补偿草稿。"""
    if proposed_type not in PROPOSED_TYPES:
        raise ValueError(f"不支持的补偿类型: {proposed_type}")
    if issue_type not in ISSUE_TYPES:
        issue_type = "other"
    if not (0 <= confidence <= 1):
        raise ValueError("置信度必须在 0-1 之间")
    if not (issue_summary or "").strip():
        raise ValueError("问题摘要不能为空")

    # 同一 trace 重试幂等
    if trace_id:
        existing = (
            await session.execute(
                select(CompensationRequest).where(
                    CompensationRequest.trace_id == trace_id
                )
            )
        ).scalars().first()
        if existing:
            return existing

    order = None
    if order_sn:
        order = await order_service.find_member_order(session, member_id, order_sn)
        if order is None:
            raise ValueError("订单不存在或不属于当前会员")
    pay_amount = _to_decimal(order.pay_amount) if order else None
    flags = list(dict.fromkeys(risk_flags or []))

    amount = _to_decimal(proposed_amount) or Decimal("0.00")
    max_amount = _to_decimal(settings.compensation_max_amount) or Decimal("0.00")
    if proposed_type == "partial_refund":
        if amount <= 0:
            raise ValueError("部分补偿金额必须大于 0")
        if pay_amount is not None and amount > pay_amount:
            raise ValueError("补偿金额不能超过订单实付金额")
        if amount > max_amount:
            raise ValueError(f"部分补偿金额超过上限 ¥{max_amount:.2f}")
    elif proposed_type == "full_refund_return":
        if order is None:
            raise ValueError("全额退货退款必须关联订单")
        if order.status in (0, 4, 5):
            raise ValueError("当前订单状态不支持全额退货退款")
        if pay_amount is None:
            raise ValueError("订单实付金额缺失")
        amount = pay_amount
        flags.append("full_refund_requires_manual_review")
    elif proposed_type in ("replacement", "none"):
        amount = Decimal("0.00")

    if confidence < float(settings.compensation_min_confidence):
        flags.append("low_confidence")

    entry = CompensationRequest(
        trace_id=trace_id,
        conversation_id=conversation_id,
        message_id=message_id,
        member_id=member_id,
        order_id=order.id if order else None,
        order_sn=order.order_sn if order else order_sn,
        issue_type=issue_type,
        issue_summary=mask_pii(issue_summary.strip())[:4000],
        evidence=mask_pii((evidence or "").strip())[:4000] or None,
        confidence=round(float(confidence), 4),
        proposed_type=proposed_type,
        proposed_amount=amount if proposed_type in ("partial_refund", "full_refund_return") else None,
        reason=(reason or "").strip()[:4000] or None,
        risk_flags=flags,
        status="pending_agent_review",
        created_at=now(),
    )
    session.add(entry)
    await session.flush()
    return entry


async def list_requests(
    session: AsyncSession,
    *,
    status: str | None = None,
    keyword: str | None = None,
    page: int = 1,
    page_size: int = 20,
) -> tuple[list[CompensationRequest], int]:
    conditions = []
    if status:
        conditions.append(CompensationRequest.status == status)
    if keyword:
        like = f"%{keyword.strip()}%"
        conditions.append(
            CompensationRequest.order_sn.like(like)
            | CompensationRequest.issue_summary.like(like)
        )
    count_stmt = select(func.count(CompensationRequest.id))
    base = select(CompensationRequest)
    for condition in conditions:
        count_stmt = count_stmt.where(condition)
        base = base.where(condition)
    total = int((await session.execute(count_stmt)).scalar_one())
    rows = (
        await session.execute(
            base.order_by(
                CompensationRequest.created_at.desc(), CompensationRequest.id.desc()
            )
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
    ).scalars().all()
    return list(rows), total


async def get_request(
    session: AsyncSession, request_id: int
) -> CompensationRequest | None:
    return await session.get(CompensationRequest, request_id)


async def review_request(
    session: AsyncSession,
    entry: CompensationRequest,
    payload: CompensationReview,
    *,
    reviewer_id: int,
    reviewer_name: str,
    settings,
) -> CompensationRequest:
    if entry.status != "pending_agent_review":
        raise ValueError("该申请已处理，不能重复审核")
    final_type = payload.final_type or entry.proposed_type
    if final_type not in PROPOSED_TYPES:
        raise ValueError("不支持的最终处理类型")
    final_amount = _to_decimal(payload.final_amount)
    if final_amount is None:
        final_amount = _to_decimal(entry.proposed_amount) or Decimal("0.00")
    max_amount = _to_decimal(settings.compensation_max_amount) or Decimal("0.00")

    if final_type == "partial_refund":
        if final_amount <= 0:
            raise ValueError("部分补偿金额必须大于 0")
        if final_amount > max_amount:
            raise ValueError(f"部分补偿金额超过上限 ¥{max_amount:.2f}")
    elif final_type in ("replacement", "none"):
        final_amount = Decimal("0.00")

    entry.status = payload.status
    entry.final_type = final_type
    entry.final_amount = final_amount
    entry.review_note = (payload.review_note or "").strip()[:2000] or None
    entry.reviewed_by = reviewer_id
    entry.reviewed_by_name = reviewer_name
    entry.reviewed_at = now()
    await session.flush()
    return entry


def to_dict(entry: CompensationRequest) -> dict[str, Any]:
    return {
        "id": entry.id,
        "trace_id": entry.trace_id,
        "conversation_id": entry.conversation_id,
        "message_id": entry.message_id,
        "member_id": entry.member_id,
        "order_id": entry.order_id,
        "order_sn": entry.order_sn,
        "issue_type": entry.issue_type,
        "issue_label": _ISSUE_LABEL.get(entry.issue_type, entry.issue_type),
        "issue_summary": entry.issue_summary,
        "evidence": entry.evidence,
        "confidence": entry.confidence,
        "proposed_type": entry.proposed_type,
        "proposed_amount": _money(entry.proposed_amount),
        "reason": entry.reason,
        "risk_flags": entry.risk_flags or [],
        "status": entry.status,
        "reviewed_by": entry.reviewed_by,
        "reviewed_by_name": entry.reviewed_by_name,
        "review_note": entry.review_note,
        "final_type": entry.final_type,
        "final_amount": _money(entry.final_amount),
        "created_at": entry.created_at.isoformat() if entry.created_at else None,
        "reviewed_at": entry.reviewed_at.isoformat() if entry.reviewed_at else None,
    }
