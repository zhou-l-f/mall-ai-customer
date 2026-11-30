"""最小可用的 HTTP MCP（JSON-RPC 2.0）服务端。

MCP 客户端（AI 工作流）通过 HTTP POST 调用本端点的 tools/call。
只暴露三个工具，且 create_compensation_request 只能创建待客服审核的草稿，
不存在任何自动退款/支付工具，这是补偿流程的硬边界。
"""

from __future__ import annotations

import json
import secrets
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import get_session
from app.schemas import CompensationReview
from app.services import compensation_service

router = APIRouter(tags=["mcp"])

PROTOCOL_VERSION = "2026-11-30"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_order_snapshot",
        "description": "按订单号读取订单快照（状态、金额、商品、物流、收货城市），用于核对用户反馈。不返回完整手机号和详细地址。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "order_sn": {"type": "string", "description": "订单号"},
                "member_id": {"type": "integer", "description": "会员 ID，用于归属校验"},
            },
            "required": ["order_sn"],
        },
    },
    {
        "name": "get_compensation_policy",
        "description": "查询指定问题类型的补偿/退货政策与金额上限。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "issue_type": {
                    "type": "string",
                    "enum": list(compensation_service.ISSUE_TYPES),
                }
            },
        },
    },
    {
        "name": "create_compensation_request",
        "description": "创建补偿性退款协助申请草稿。只能创建 pending_agent_review 草稿，不能直接退款，最终由客服人工确认。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "trace_id": {"type": "string"},
                "conversation_id": {"type": "integer"},
                "message_id": {"type": "integer"},
                "member_id": {"type": "integer"},
                "order_sn": {"type": "string"},
                "issue_type": {"type": "string"},
                "issue_summary": {"type": "string"},
                "evidence": {"type": "string"},
                "confidence": {"type": "number"},
                "proposed_type": {
                    "type": "string",
                    "enum": list(compensation_service.PROPOSED_TYPES),
                },
                "proposed_amount": {"type": "number"},
                "reason": {"type": "string"},
                "risk_flags": {"type": "array", "items": {"type": "string"}},
            },
            "required": [
                "conversation_id",
                "member_id",
                "issue_type",
                "issue_summary",
                "confidence",
                "proposed_type",
            ],
        },
    },
]


def _text_result(payload: Any) -> dict[str, Any]:
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(payload, ensure_ascii=False, default=str),
            }
        ],
        "isError": False,
    }


def _error_result(message: str) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": message}],
        "isError": True,
    }


def _check_token(request: Request, token: str | None) -> None:
    secret = request.app.state.settings.mcp_shared_secret
    if not secret:
        return
    if not token or not secrets.compare_digest(str(token), str(secret)):
        raise HTTPException(status_code=401, detail="invalid MCP token")


async def _call_tool(
    request: Request, session: AsyncSession, name: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    settings = request.app.state.settings
    if name == "get_order_snapshot":
        order_sn = str(arguments.get("order_sn") or "").strip()
        if not order_sn:
            return _error_result("order_sn 不能为空")
        snapshot = await compensation_service.order_snapshot(
            session, order_sn, arguments.get("member_id")
        )
        if snapshot is None:
            return _error_result("订单不存在或不属于当前会员")
        return _text_result(snapshot)

    if name == "get_compensation_policy":
        issue_type = str(arguments.get("issue_type") or "other")
        return _text_result(
            {
                "issue_type": issue_type,
                "policy": compensation_service.policy_text(issue_type),
                "partial_refund_max_amount": settings.compensation_max_amount,
                "min_confidence": settings.compensation_min_confidence,
                "note": "AI 只能创建协助申请，最终赔付由客服审核确认。",
            }
        )

    if name == "create_compensation_request":
        try:
            entry = await compensation_service.create_request(
                session,
                settings=settings,
                trace_id=arguments.get("trace_id"),
                conversation_id=int(arguments["conversation_id"]),
                message_id=arguments.get("message_id"),
                member_id=int(arguments["member_id"]),
                order_sn=arguments.get("order_sn"),
                issue_type=str(arguments.get("issue_type") or "other"),
                issue_summary=str(arguments.get("issue_summary") or ""),
                evidence=arguments.get("evidence"),
                confidence=float(arguments.get("confidence") or 0),
                proposed_type=str(arguments.get("proposed_type") or "none"),
                proposed_amount=arguments.get("proposed_amount"),
                reason=arguments.get("reason"),
                risk_flags=list(arguments.get("risk_flags") or []),
            )
            await session.commit()
        except (ValueError, KeyError, TypeError) as exc:
            await session.rollback()
            return _error_result(f"补偿申请校验失败: {exc}")
        return _text_result(compensation_service.to_dict(entry))

    return _error_result(f"未知工具: {name}")


@router.post("")
async def mcp_endpoint(
    request: Request,
    payload: dict[str, Any],
    session: AsyncSession = Depends(get_session),
    x_mcp_token: str | None = Header(default=None, alias="X-MCP-Token"),
) -> Any:
    _check_token(request, x_mcp_token)
    method = payload.get("method")
    request_id = payload.get("id")
    params = payload.get("params") or {}

    if method and str(method).startswith("notifications/"):
        return Response(status_code=202)

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "mall-customer-mcp", "version": "1.0.0"},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": request_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        name = str(params.get("name") or "")
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32602, "message": "arguments 必须是对象"},
            }
        result = await _call_tool(request, session, name, arguments)
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": -32601, "message": f"method not found: {method}"},
    }
