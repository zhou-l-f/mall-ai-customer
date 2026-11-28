"""WebSocket 实时消息通道。"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from app.auth import authenticate
from app.services import conversation_service
from app.ws_manager import manager

logger = logging.getLogger(__name__)

router = APIRouter(tags=["websocket"])


async def _resolve_principal(websocket: WebSocket, token: str | None, realm: str):
    settings = websocket.app.state.settings
    sessionmaker = websocket.app.state.sessionmaker
    if not token:
        return None
    async with sessionmaker() as session:
        return await authenticate(session, token, settings, realm=realm)


@router.websocket("/ws/chat")
async def member_chat(websocket: WebSocket, token: str | None = Query(default=None)):
    principal = await _resolve_principal(websocket, token, "member")
    if principal is None:
        await websocket.close(code=4401, reason="unauthorized")
        return

    await manager.connect_member(websocket, principal.id)
    await websocket.send_json(
        {
            "type": "connected",
            "principal": {
                "kind": principal.kind,
                "id": principal.id,
                "username": principal.username,
                "nickname": principal.display_name,
            },
        }
    )
    try:
        while True:
            data = await websocket.receive_json()
            await _handle_client_event(websocket, data, principal, realm="member")
    except WebSocketDisconnect:
        pass
    except Exception:  # noqa: BLE001
        logger.exception("member websocket error member_id=%s", principal.id)
    finally:
        await manager.disconnect_member(websocket, principal.id)


@router.websocket("/ws/agent")
async def agent_chat(websocket: WebSocket, token: str | None = Query(default=None)):
    principal = await _resolve_principal(websocket, token, "admin")
    if principal is None:
        await websocket.close(code=4401, reason="unauthorized")
        return

    await manager.connect_agent(websocket)
    await websocket.send_json(
        {
            "type": "connected",
            "principal": {
                "kind": principal.kind,
                "id": principal.id,
                "username": principal.username,
                "nickname": principal.display_name,
                "roles": principal.roles,
            },
        }
    )
    try:
        while True:
            data = await websocket.receive_json()
            await _handle_client_event(websocket, data, principal, realm="admin")
    except WebSocketDisconnect:
        pass
    except Exception:  # noqa: BLE001
        logger.exception("agent websocket error admin_id=%s", principal.id)
    finally:
        await manager.disconnect_agent(websocket)


async def _handle_client_event(
    websocket: WebSocket, data: dict, principal, *, realm: str
) -> None:
    event_type = data.get("type")
    if event_type == "ping":
        await websocket.send_json({"type": "pong"})
        return
    if event_type != "read":
        return

    conversation_id = data.get("conversation_id")
    if not isinstance(conversation_id, int):
        return
    sessionmaker = websocket.app.state.sessionmaker
    try:
        async with sessionmaker() as session:
            if realm == "member":
                conv = await conversation_service.get_member_conversation(
                    session, conversation_id, principal.id
                )
                reader = "member"
            else:
                conv = await conversation_service.get_conversation(
                    session, conversation_id
                )
                reader = "agent"
            await conversation_service.mark_read(session, conv, reader)
            await session.commit()
        await websocket.send_json({"type": "read", "conversation_id": conversation_id})
    except Exception:  # noqa: BLE001 - 已读失败不阻断连接
        logger.warning("websocket mark_read failed", exc_info=True)
