"""三服务真实联调：mall-admin 登录、mall-portal 登录、mall-customer 客服链路。

前置：
  - MySQL / Redis / mall-admin:8080 / mall-portal:8085 / mall-customer:8090 已启动
  - 环境变量 DB_PASSWORD、DEEPSEEK_API_KEY_MALL 可用
运行：
  conda run -n mall python scripts/integration_test.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
from sqlalchemy import text  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db import build_engine  # noqa: E402

ADMIN_BASE = "http://127.0.0.1:8080"
PORTAL_BASE = "http://127.0.0.1:8085"
CS_BASE = "http://127.0.0.1:8090"
ORDER_SN = "SK20261129000000000099"
ADMIN_USER = "csagent"
ADMIN_PASSWORD = "CsAgent@123"
MEMBER_USER = "cstest"
MEMBER_PASSWORD = "CsTest@123"

passed: list[str] = []


def check(name: str, condition: bool, detail: object = "") -> None:
    if not condition:
        raise AssertionError(f"{name} failed: {detail}")
    passed.append(name)
    print(f"[ok] {name}")


async def prepare_order() -> tuple[int, int]:
    settings = get_settings()
    engine = build_engine(settings)
    async with engine.begin() as conn:
        row = (
            await conn.execute(
                text("SELECT id FROM ums_member WHERE username=:u"),
                {"u": MEMBER_USER},
            )
        ).first()
        if not row:
            raise RuntimeError("member cstest 不存在，请先创建")
        member_id = int(row[0])
        await conn.execute(
            text("DELETE FROM oms_order WHERE order_sn=:sn"), {"sn": ORDER_SN}
        )
        await conn.execute(
            text(
                """
                INSERT INTO oms_order
                  (member_id, order_sn, create_time, member_username, total_amount,
                   pay_amount, freight_amount, pay_type, status, receiver_name,
                   receiver_phone, receiver_province, receiver_city, receiver_region,
                   receiver_detail_address, note, delete_status, delivery_company,
                   delivery_sn, payment_time, modify_time)
                VALUES
                  (:member_id, :sn, NOW(), :username, 189.00, 189.00, 0.00, 1, 2,
                   '联调收货人', '13700001111', '广东省', '深圳市', '南山区',
                   '科技园 1 号', '联调订单', 0, '顺丰', 'SF9876543210', NOW(), NOW())
                """
            ),
            {"member_id": member_id, "sn": ORDER_SN, "username": MEMBER_USER},
        )
        order_id = int(
            (
                await conn.execute(
                    text("SELECT id FROM oms_order WHERE order_sn=:sn"), {"sn": ORDER_SN}
                )
            ).scalar_one()
        )
        await conn.execute(
            text("DELETE FROM oms_order_item WHERE order_id=:oid"), {"oid": order_id}
        )
        await conn.execute(
            text(
                """
                INSERT INTO oms_order_item
                  (order_id, order_sn, product_id, product_name, product_price,
                   product_quantity, product_sku_id, product_attr)
                VALUES (:oid, :sn, 1, '联调测试商品', 189.00, 1, 1, '默认规格')
                """
            ),
            {"oid": order_id, "sn": ORDER_SN},
        )
    await engine.dispose()
    return member_id, order_id


async def main() -> None:
    member_id, _order_id = await prepare_order()
    async with httpx.AsyncClient(timeout=120.0) as http:
        # 1. mall-admin 登录
        admin_login = await http.post(
            f"{ADMIN_BASE}/admin/login",
            json={"username": ADMIN_USER, "password": ADMIN_PASSWORD},
        )
        check("mall-admin 登录", admin_login.status_code == 200, admin_login.text)
        admin_token = admin_login.json()["data"]["token"]

        # 2. mall-portal 登录（表单参数）
        member_login = await http.post(
            f"{PORTAL_BASE}/sso/login",
            data={"username": MEMBER_USER, "password": MEMBER_PASSWORD},
        )
        check("mall-portal 登录", member_login.status_code == 200, member_login.text)
        member_token = member_login.json()["data"]["token"]

        admin_headers = {"Authorization": f"Bearer {admin_token}"}
        member_headers = {"Authorization": f"Bearer {member_token}"}

        # 3. 双身份进入客服服务
        admin_me = await http.get(f"{CS_BASE}/api/auth/me", headers=admin_headers)
        check("客服管理员身份", admin_me.status_code == 200, admin_me.text)
        check(
            "客服资源返回",
            "/api/agent/**" in admin_me.json()["resources"],
            admin_me.text,
        )
        member_me = await http.get(f"{CS_BASE}/api/auth/me", headers=member_headers)
        check("商城会员身份", member_me.status_code == 200, member_me.text)
        check("会员不能访问客服接口", (
            await http.get(f"{CS_BASE}/api/agent/stats", headers=member_headers)
        ).status_code == 401)

        # 4. 向量知识库
        stats = await http.get(f"{CS_BASE}/api/agent/vector/stats", headers=admin_headers)
        check("向量索引状态", stats.status_code == 200 and stats.json()["vector_total"] > 0, stats.text)
        search = await http.get(
            f"{CS_BASE}/api/agent/vector/search",
            params={"q": "退款多久到账"},
            headers=admin_headers,
        )
        check("向量检索", search.status_code == 200 and bool(search.json()["items"]), search.text)

        # 5. 会员发起带订单号的商品破损反馈，触发 AI 决策 + MCP 草稿
        feedback = f"订单 {ORDER_SN} 收到的商品破损严重，要求补偿"
        created = await http.post(
            f"{CS_BASE}/api/chat/conversations",
            json={"content": feedback},
            headers=member_headers,
        )
        check("会员创建会话", created.status_code == 200, created.text)
        conversation_id = created.json()["conversation"]["id"]

        detail = await http.get(
            f"{CS_BASE}/api/chat/conversations/{conversation_id}",
            headers=member_headers,
        )
        ai_messages = [
            item for item in detail.json()["messages"] if item["sender_type"] == "ai"
        ]
        for _ in range(45):
            if ai_messages:
                break
            await asyncio.sleep(1)
            detail = await http.get(
                f"{CS_BASE}/api/chat/conversations/{conversation_id}",
                headers=member_headers,
            )
            ai_messages = [
                item for item in detail.json()["messages"] if item["sender_type"] == "ai"
            ]
        check("AI 自动回复", bool(ai_messages), detail.text)
        print("  AI 回复:", ai_messages[-1]["content"][:300])
        check("AI 回复不承诺已退款", "已退款" not in ai_messages[-1]["content"])

        comps = await http.get(
            f"{CS_BASE}/api/agent/compensation?status=pending_agent_review",
            headers=admin_headers,
        )
        check("补偿草稿列表", comps.status_code == 200, comps.text)
        matched = [
            item
            for item in comps.json()["items"]
            if item["conversation_id"] == conversation_id
        ]
        check("MCP 创建待审核草稿", bool(matched), comps.text)
        draft = matched[0]
        check("草稿金额不超过订单实付", 0 < draft["proposed_amount"] <= 189, draft)
        check("草稿等待客服确认", draft["status"] == "pending_agent_review", draft)

        # 6. AI 轨迹：反馈、规范化、步骤、决策、token
        trace = await http.get(
            f"{CS_BASE}/api/agent/ai-runs/trace/{draft['trace_id']}",
            headers=admin_headers,
        )
        check("AI 轨迹记录", trace.status_code == 200, trace.text)
        trace_data = trace.json()
        check("轨迹包含原始反馈", trace_data["user_feedback"] == feedback, trace_data)
        check("轨迹包含规范化结果", bool(trace_data["trace"]["normalized"]), trace_data)
        check("轨迹包含工作流步骤", len(trace_data["trace"]["steps"]) >= 4, trace_data)
        print(
            "  token:",
            trace_data.get("token_usage"),
            "model:",
            trace_data.get("model"),
        )

        # 7. 客服手动修改并确认
        reviewed = await http.post(
            f"{CS_BASE}/api/agent/compensation/{draft['id']}/review",
            json={
                "status": "approved",
                "final_type": "partial_refund",
                "final_amount": 30,
                "review_note": "联调：客服核对订单与破损描述后确认",
            },
            headers=admin_headers,
        )
        check("客服审核补偿", reviewed.status_code == 200, reviewed.text)
        check("审核金额落库", reviewed.json()["final_amount"] == 30.0, reviewed.text)
        check("审核人记录", reviewed.json()["reviewed_by_name"] == "客服专员", reviewed.text)

        print(f"\nALL PASSED ({len(passed)} checks), member_id={member_id}")


if __name__ == "__main__":
    asyncio.run(main())
