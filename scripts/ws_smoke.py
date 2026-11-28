"""端到端 WebSocket 冒烟脚本（需要服务已启动、MySQL/Redis/DeepSeek 可用）。

用法：
    python scripts/ws_smoke.py
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.auth import create_token
from app.config import get_settings

BASE = "http://127.0.0.1:8090"
WS = "ws://127.0.0.1:8090"


async def collect(ws, done, seconds: float = 90):
    """收集事件，直到 done(event) 为真或超时。"""
    events = []
    try:
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=seconds)
            event = json.loads(raw)
            events.append(event)
            if done(event):
                return events
    except asyncio.TimeoutError:
        return events


async def main() -> None:
    settings = get_settings()
    member_token = create_token("test", settings.jwt_member_secret)
    admin_token = create_token("admin", settings.jwt_admin_secret)
    member_headers = {"Authorization": f"Bearer {member_token}"}

    async with httpx.AsyncClient(base_url=BASE, timeout=60) as client:
        resp = await client.post(
            "/api/chat/conversations", headers=member_headers, json={}
        )
        resp.raise_for_status()
        conversation = resp.json()["conversation"]
        conversation_id = conversation["id"]
        print("conversation", conversation_id, conversation["status"])

        async with (
            websockets.connect(f"{WS}/ws/chat?token={member_token}") as member_ws,
            websockets.connect(f"{WS}/ws/agent?token={admin_token}") as agent_ws,
        ):
            member_hello = json.loads(await member_ws.recv())
            agent_hello = json.loads(await agent_ws.recv())
            print("connected", member_hello["type"], agent_hello["type"])

            resp = await client.post(
                f"/api/chat/conversations/{conversation_id}/messages",
                headers=member_headers,
                json={"content": "你好，我的订单什么时候发货？"},
            )
            resp.raise_for_status()
            print("sent", resp.json()["id"])

            agent_events = await collect(
                agent_ws,
                lambda e: e.get("type") == "message"
                and e.get("message", {}).get("sender_type") == "ai",
            )
            agent_types = [
                (e["type"], e.get("message", {}).get("sender_type")) for e in agent_events
            ]
            print("agent events", agent_types)

            member_events = await collect(
                member_ws,
                lambda e: e.get("type") == "message"
                and e.get("message", {}).get("sender_type") == "ai",
            )

            await agent_ws.send(
                json.dumps({"type": "read", "conversation_id": conversation_id})
            )
            for _ in range(5):
                event = json.loads(await asyncio.wait_for(agent_ws.recv(), timeout=10))
                if event.get("type") == "read":
                    print("read ack", event["conversation_id"])
                    break
            else:
                raise RuntimeError("no read ack")

            ai_replies = [
                e for e in member_events if e.get("message", {}).get("sender_type") == "ai"
            ]
            if not ai_replies:
                raise RuntimeError("member did not receive AI reply")
            print("AI reply:", ai_replies[-1]["message"]["content"][:80])


if __name__ == "__main__":
    asyncio.run(main())
