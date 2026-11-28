"""订单查询服务（复用 mall 现有 oms_order 表）。"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import oms_order_item_table, oms_order_table, ums_member_table
from app.schemas import OrderItemOut, OrderOut

ORDER_STATUS_TEXT = {
    0: "待付款",
    1: "待发货",
    2: "已发货",
    3: "已完成",
    4: "已关闭",
    5: "无效订单",
}

PAY_TYPE_TEXT = {
    0: "未支付",
    1: "支付宝",
    2: "微信",
}

ORDER_STATUS_FILTER = {v: k for k, v in ORDER_STATUS_TEXT.items()}


def _money(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, Decimal):
        return float(value)
    return float(value)


def _order_base_columns():
    return (
        oms_order_table.c.id,
        oms_order_table.c.order_sn,
        oms_order_table.c.member_id,
        oms_order_table.c.member_username,
        oms_order_table.c.status,
        oms_order_table.c.pay_type,
        oms_order_table.c.total_amount,
        oms_order_table.c.pay_amount,
        oms_order_table.c.freight_amount,
        oms_order_table.c.create_time,
        oms_order_table.c.payment_time,
        oms_order_table.c.delivery_time,
        oms_order_table.c.receive_time,
        oms_order_table.c.receiver_name,
        oms_order_table.c.receiver_phone,
        oms_order_table.c.receiver_province,
        oms_order_table.c.receiver_city,
        oms_order_table.c.receiver_region,
        oms_order_table.c.receiver_detail_address,
        oms_order_table.c.delivery_company,
        oms_order_table.c.delivery_sn,
        oms_order_table.c.note,
    )


def _to_order(row: Any, items: list[Any] | None = None) -> OrderOut:
    address = "".join(
        filter(
            None,
            [
                row["receiver_province"] or "",
                row["receiver_city"] or "",
                row["receiver_region"] or "",
                row["receiver_detail_address"] or "",
            ],
        )
    )
    status = int(row["status"]) if row["status"] is not None else 0
    pay_type = int(row["pay_type"]) if row["pay_type"] is not None else 0
    return OrderOut(
        id=int(row["id"]),
        order_sn=row["order_sn"] or "",
        member_id=int(row["member_id"]),
        member_username=row["member_username"],
        status=status,
        status_text=ORDER_STATUS_TEXT.get(status, "未知状态"),
        pay_type=pay_type,
        pay_type_text=PAY_TYPE_TEXT.get(pay_type, "未知"),
        total_amount=_money(row["total_amount"]),
        pay_amount=_money(row["pay_amount"]),
        freight_amount=_money(row["freight_amount"]),
        create_time=row["create_time"],
        payment_time=row["payment_time"],
        delivery_time=row["delivery_time"],
        receive_time=row["receive_time"],
        receiver_name=row["receiver_name"],
        receiver_phone=row["receiver_phone"],
        receiver_address=address or None,
        delivery_company=row["delivery_company"],
        delivery_sn=row["delivery_sn"],
        note=row["note"],
        items=[
            OrderItemOut(
                product_name=item["product_name"],
                product_pic=item["product_pic"],
                product_quantity=item["product_quantity"],
                product_price=_money(item["product_price"]),
                product_attr=item["product_attr"],
            )
            for item in (items or [])
        ],
    )


async def _load_items(
    session: AsyncSession, order_ids: list[int]
) -> dict[int, list[Any]]:
    if not order_ids:
        return {}
    rows = (
        await session.execute(
            select(
                oms_order_item_table.c.order_id,
                oms_order_item_table.c.product_name,
                oms_order_item_table.c.product_pic,
                oms_order_item_table.c.product_quantity,
                oms_order_item_table.c.product_price,
                oms_order_item_table.c.product_attr,
            ).where(oms_order_item_table.c.order_id.in_(order_ids))
        )
    ).mappings().all()
    grouped: dict[int, list[Any]] = {}
    for row in rows:
        grouped.setdefault(int(row["order_id"]), []).append(row)
    return grouped


def _order_filter(member_id: int | None, order_sn: str | None):
    conditions = [oms_order_table.c.delete_status == 0]
    if member_id is not None:
        conditions.append(oms_order_table.c.member_id == member_id)
    if order_sn:
        conditions.append(oms_order_table.c.order_sn == order_sn)
    return conditions


async def list_member_orders(
    session: AsyncSession, member_id: int, limit: int = 5
) -> list[OrderOut]:
    rows = (
        await session.execute(
            select(*_order_base_columns())
            .where(*_order_filter(member_id, None))
            .order_by(oms_order_table.c.create_time.desc(), oms_order_table.c.id.desc())
            .limit(min(max(limit, 1), 20))
        )
    ).mappings().all()
    items = await _load_items(session, [int(r["id"]) for r in rows])
    return [_to_order(row, items.get(int(row["id"]))) for row in rows]


async def find_member_order(
    session: AsyncSession, member_id: int, order_sn: str
) -> OrderOut | None:
    row = (
        await session.execute(
            select(*_order_base_columns()).where(
                *_order_filter(member_id, order_sn.strip())
            )
        )
    ).mappings().first()
    if not row:
        return None
    items = await _load_items(session, [int(row["id"])])
    return _to_order(row, items.get(int(row["id"])))


async def find_order_by_sn(session: AsyncSession, order_sn: str) -> OrderOut | None:
    row = (
        await session.execute(
            select(*_order_base_columns()).where(*_order_filter(None, order_sn.strip()))
        )
    ).mappings().first()
    if not row:
        return None
    items = await _load_items(session, [int(row["id"])])
    return _to_order(row, items.get(int(row["id"])))


async def search_orders(
    session: AsyncSession,
    *,
    keyword: str | None = None,
    status: int | None = None,
    page: int = 1,
    page_size: int = 10,
) -> tuple[list[OrderOut], int]:
    conditions = [oms_order_table.c.delete_status == 0]
    if status is not None:
        conditions.append(oms_order_table.c.status == status)
    if keyword:
        like = f"%{keyword.strip()}%"
        conditions.append(
            or_(
                oms_order_table.c.order_sn.like(like),
                oms_order_table.c.member_username.like(like),
                oms_order_table.c.receiver_name.like(like),
                oms_order_table.c.receiver_phone.like(like),
            )
        )

    count_stmt = select(func.count(oms_order_table.c.id))
    for cond in conditions:
        count_stmt = count_stmt.where(cond)
    total = (await session.execute(count_stmt)).scalar_one()

    rows = (
        await session.execute(
            select(*_order_base_columns())
            .where(*conditions)
            .order_by(oms_order_table.c.create_time.desc(), oms_order_table.c.id.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
    ).mappings().all()
    items = await _load_items(session, [int(r["id"]) for r in rows])
    return [_to_order(row, items.get(int(row["id"]))) for row in rows], int(total)


async def get_member(session: AsyncSession, member_id: int) -> dict[str, Any] | None:
    row = (
        await session.execute(
            select(
                ums_member_table.c.id,
                ums_member_table.c.username,
                ums_member_table.c.nickname,
                ums_member_table.c.phone,
                ums_member_table.c.icon,
                ums_member_table.c.create_time,
            ).where(ums_member_table.c.id == member_id)
        )
    ).mappings().first()
    return dict(row) if row else None


def format_orders_for_ai(orders: list[OrderOut]) -> str:
    if not orders:
        return ""
    lines: list[str] = []
    for order in orders:
        items = "、".join(
            f"{item.product_name or '商品'}×{item.product_quantity or 1}"
            for item in order.items
        )
        line = (
            f"- 订单号 {order.order_sn}，状态：{order.status_text}，"
            f"实付 ¥{order.pay_amount if order.pay_amount is not None else '未知'}"
        )
        if items:
            line += f"，商品：{items}"
        if order.create_time:
            line += f"，下单时间：{order.create_time:%Y-%m-%d %H:%M}"
        if order.delivery_company or order.delivery_sn:
            line += (
                f"，物流：{order.delivery_company or ''} {order.delivery_sn or ''}".rstrip()
            )
        lines.append(line)
    return "\n".join(lines)


def format_order_detail_for_ai(order: OrderOut) -> str:
    lines = [
        f"订单号：{order.order_sn}",
        f"状态：{order.status_text}",
        f"实付金额：¥{order.pay_amount if order.pay_amount is not None else '未知'}",
    ]
    if order.create_time:
        lines.append(f"下单时间：{order.create_time:%Y-%m-%d %H:%M}")
    if order.items:
        lines.append(
            "商品："
            + "、".join(
                f"{item.product_name or '商品'}×{item.product_quantity or 1}"
                for item in order.items
            )
        )
    if order.delivery_company or order.delivery_sn:
        lines.append(f"物流：{order.delivery_company or ''} {order.delivery_sn or ''}")
    if order.receiver_address:
        lines.append(f"收货地址：{order.receiver_address}")
    return "；".join(lines)
