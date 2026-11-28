"""WebSocket 连接管理与消息广播。

单进程内存实现：适用于 uvicorn 单 worker 部署。多 worker/多实例部署时
需要替换为 Redis Pub/Sub 广播。
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import WebSocket

from app.schemas import ConversationOut, MessageOut

logger = logging.getLogger(__name__)


class ConnectionManager:
    def __init__(self) -> None:
        self._member_connections: dict[int, set[WebSocket]] = {}
        self._agent_connections: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # 连接生命周期
    # ------------------------------------------------------------------
    async def connect_member(self, websocket: WebSocket, member_id: int) -> None:
        await websocket.accept()
        async with self._lock:
            self._member_connections.setdefault(member_id, set()).add(websocket)
        logger.info("member ws connected member_id=%s", member_id)

    async def connect_agent(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._agent_connections.add(websocket)
        logger.info("agent ws connected")

    async def disconnect_member(self, websocket: WebSocket, member_id: int) -> None:
        async with self._lock:
            conns = self._member_connections.get(member_id)
            if conns:
                conns.discard(websocket)
                if not conns:
                    self._member_connections.pop(member_id, None)

    async def disconnect_agent(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._agent_connections.discard(websocket)

    # ------------------------------------------------------------------
    # 推送
    # ------------------------------------------------------------------
    async def _send_many(
        self, connections: set[WebSocket], payload: dict[str, Any]
    ) -> list[WebSocket]:
        if not connections:
            return []
        dead: list[WebSocket] = []
        for ws in list(connections):
            try:
                await ws.send_json(payload)
            except Exception:  # noqa: BLE001 - 已断开的连接直接清理
                dead.append(ws)
        return dead

    async def publish_to_member(self, member_id: int, payload: dict[str, Any]) -> None:
        async with self._lock:
            conns = set(self._member_connections.get(member_id, set()))
        dead = await self._send_many(conns, payload)
        if dead:
            async with self._lock:
                live = self._member_connections.get(member_id)
                if live:
                    for ws in dead:
                        live.discard(ws)
                    if not live:
                        self._member_connections.pop(member_id, None)

    async def publish_to_agents(self, payload: dict[str, Any]) -> None:
        async with self._lock:
            conns = set(self._agent_connections)
        dead = await self._send_many(conns, payload)
        if dead:
            async with self._lock:
                for ws in dead:
                    self._agent_connections.discard(ws)

    async def publish_message(
        self,
        *,
        conversation_id: int,
        member_id: int,
        message: MessageOut,
        conversation: ConversationOut,
    ) -> None:
        payload = {
            "type": "message",
            "conversation_id": conversation_id,
            "message": message.model_dump(mode="json"),
            "conversation": conversation.model_dump(mode="json"),
        }
        await self.publish_to_member(member_id, payload)
        await self.publish_to_agents(payload)

    async def publish_conversation(
        self, conversation: ConversationOut, event_type: str = "conversation"
    ) -> None:
        payload = {
            "type": event_type,
            "conversation_id": conversation.id,
            "conversation": conversation.model_dump(mode="json"),
        }
        await self.publish_to_member(conversation.member_id, payload)
        await self.publish_to_agents(payload)


manager = ConnectionManager()
