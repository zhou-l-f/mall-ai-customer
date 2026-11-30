"""图执行异常时必须清理 checkpoint，避免下一轮被误判为待恢复。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.services.agent_graph import CustomerServiceWorkflow
from app.services.ai_service import AIService


class _StubCheckpointer:
    def __init__(self) -> None:
        self.deleted: list[str] = []

    async def adelete_thread(self, thread_id: str) -> None:
        self.deleted.append(thread_id)


class _FailingGraph:
    async def aget_state(self, config):  # noqa: ANN001
        return SimpleNamespace(next=())

    async def ainvoke(self, *args, **kwargs):  # noqa: ANN002, ANN003
        raise RuntimeError("boom")


async def test_invoke_clears_checkpoint_on_error(settings):
    workflow = CustomerServiceWorkflow(settings, AIService(settings), mcp_client=None)
    checkpointer = _StubCheckpointer()
    workflow.checkpointer = checkpointer
    workflow.graph = _FailingGraph()
    conversation = SimpleNamespace(id=7, member_id=1, member_username="tester")

    with pytest.raises(RuntimeError):
        await workflow.invoke(
            session=object(),
            conversation=conversation,
            question="hi",
            history=[],
            manager=None,
            message_id=1,
        )

    assert checkpointer.deleted == ["7"]
