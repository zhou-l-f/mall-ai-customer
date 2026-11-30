"""并发控制：会话锁、视觉模型并发上限与隐式重试。"""

from __future__ import annotations

import asyncio

from app.services import vision_service
from app.services.concurrency import KeyedLockPool


async def test_keyed_lock_serializes_same_key():
    pool = KeyedLockPool()
    events: list[str] = []

    async def worker(name: str, delay: float) -> None:
        async with pool.hold("conversation-1"):
            events.append(f"{name}-in")
            await asyncio.sleep(delay)
            events.append(f"{name}-out")

    await asyncio.gather(worker("a", 0.02), worker("b", 0.0))
    pairs = list(zip(events[::2], events[1::2]))
    assert len(pairs) == 2
    for entered, left in pairs:
        assert left == entered.replace("-in", "-out")


class _Response:
    def __init__(self, status_code: int, payload: dict | None = None) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = "" if payload is None else str(payload)

    def json(self) -> dict:
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class _FakeClient:
    def __init__(self, *args, **kwargs) -> None:
        self.calls = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def post(self, url, json=None, headers=None):
        self.calls += 1
        return _Response(200, {"choices": [{"message": {"content": "{}"}}]})


async def test_vision_retries_429_then_succeeds(settings, monkeypatch):
    """429 时隐式退避重试，最终成功返回结构化结果。"""

    async def fake_load(_settings, _url):
        return b"fake-image", "image/jpeg"

    calls = {"count": 0}
    ok_payload = {
        "choices": [
            {
                "message": {
                    "content": '{"relevant": true, "matches_issue": true, '
                    '"issue_type": "damage", "image_quality": "clear", '
                    '"visible_issue": "纸箱破损", "description": "纸箱破损", '
                    '"severity": "medium", "confidence": 0.9, "risk_flags": []}'
                }
            }
        ],
        "model": "glm-test",
    }

    class _RetryClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None, headers=None):
            calls["count"] += 1
            if calls["count"] < 3:
                return _Response(429, None)
            return _Response(200, ok_payload)

    monkeypatch.setattr(vision_service, "_load_image", fake_load)
    monkeypatch.setattr(vision_service.httpx, "AsyncClient", _RetryClient)

    tuned = settings.model_copy(
        update={
            "vision_enabled": True,
            "glm_api_key": "test-key",
            "vision_max_attempts": 3,
            "vision_retry_base_seconds": 0.0,
        }
    )
    result = await vision_service.analyze_images(
        tuned,
        ["http://test/uploads/a.jpg"],
        issue_type="damage",
        question="纸箱破损",
    )
    assert calls["count"] == 3
    assert result["ok"] is True
    assert result["issue_type"] == "damage"
    assert result["confidence"] == 0.9


async def test_vision_limiter_caps_concurrency(settings, monkeypatch):
    """并发超过上限时排队，峰值不超过配置值。"""

    async def fake_load(_settings, _url):
        return b"fake-image", "image/jpeg"

    state = {"active": 0, "peak": 0}

    class _SlowClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None, headers=None):
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            await asyncio.sleep(0.02)
            state["active"] -= 1
            return _Response(
                200, {"choices": [{"message": {"content": "{}"}}]}
            )

    monkeypatch.setattr(vision_service, "_load_image", fake_load)
    monkeypatch.setattr(vision_service.httpx, "AsyncClient", _SlowClient)

    tuned = settings.model_copy(
        update={
            "vision_enabled": True,
            "glm_api_key": "test-key",
            "vision_max_concurrency": 3,
            "vision_max_attempts": 1,
        }
    )
    limiter = asyncio.Semaphore(3)
    await asyncio.gather(
        *[
            vision_service.analyze_images(
                tuned,
                [f"http://test/uploads/{index}.jpg"],
                issue_type="damage",
                question="纸箱破损",
                limiter=limiter,
            )
            for index in range(8)
        ]
    )
    assert state["peak"] <= 3
