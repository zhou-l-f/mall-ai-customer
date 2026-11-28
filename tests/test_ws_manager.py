"""WebSocket 连接管理器单元测试（不依赖真实网络）。"""

from __future__ import annotations

from app.ws_manager import ConnectionManager


class FakeWebSocket:
    def __init__(self, fail: bool = False) -> None:
        self.accepted = False
        self.fail = fail
        self.sent: list[dict] = []

    async def accept(self) -> None:
        self.accepted = True

    async def send_json(self, payload: dict) -> None:
        if self.fail:
            raise RuntimeError("connection closed")
        self.sent.append(payload)


async def test_member_broadcast_only_to_same_member():
    manager = ConnectionManager()
    member_one = FakeWebSocket()
    member_two = FakeWebSocket()
    await manager.connect_member(member_one, 1)
    await manager.connect_member(member_two, 2)
    assert member_one.accepted and member_two.accepted

    await manager.publish_to_member(1, {"type": "message", "id": 10})
    assert member_one.sent == [{"type": "message", "id": 10}]
    assert member_two.sent == []


async def test_agent_broadcast():
    manager = ConnectionManager()
    first = FakeWebSocket()
    second = FakeWebSocket()
    await manager.connect_agent(first)
    await manager.connect_agent(second)

    await manager.publish_to_agents({"type": "conversation_closed"})
    assert first.sent == [{"type": "conversation_closed"}]
    assert second.sent == [{"type": "conversation_closed"}]


async def test_dead_connections_are_cleaned_up():
    manager = ConnectionManager()
    alive = FakeWebSocket()
    dead = FakeWebSocket(fail=True)
    await manager.connect_member(alive, 1)
    await manager.connect_member(dead, 1)
    await manager.connect_agent(dead)

    await manager.publish_to_member(1, {"type": "ping"})
    await manager.publish_to_agents({"type": "ping"})
    assert alive.sent == [{"type": "ping"}]
    assert manager._member_connections[1] == {alive}
    assert manager._agent_connections == set()


async def test_disconnect_removes_empty_member_bucket():
    manager = ConnectionManager()
    websocket = FakeWebSocket()
    await manager.connect_member(websocket, 7)
    await manager.disconnect_member(websocket, 7)
    assert 7 not in manager._member_connections
