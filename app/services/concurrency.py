"""并发控制：同一会话串行执行，避免 checkpoint 与消息顺序竞争。"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from contextlib import asynccontextmanager
from typing import AsyncIterator


class KeyedLockPool:
    """按 key 串行化的异步锁池。

    同一 key 的调用排队执行；最后一个持有者退出后回收锁，避免长期运行内存增长。
    """

    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}
        self._waiters: dict[str, int] = defaultdict(int)

    @asynccontextmanager
    async def hold(self, key: str) -> AsyncIterator[None]:
        key = str(key)
        self._waiters[key] += 1
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        try:
            async with lock:
                yield
        finally:
            self._waiters[key] -= 1
            if self._waiters[key] <= 0:
                self._waiters.pop(key, None)
                self._locks.pop(key, None)


conversation_locks = KeyedLockPool()
