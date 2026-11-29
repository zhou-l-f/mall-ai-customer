"""HTTP MCP 客户端：AI 工作流通过它调用补偿工具。

生产环境走本机 HTTP；测试环境可注入 FastAPI app，使用 httpx ASGITransport，
仍然是完整的 HTTP JSON-RPC 往返，而不是直接函数调用。
"""

from __future__ import annotations

import json
import itertools
from typing import Any

import httpx

from app.config import Settings


class McpError(RuntimeError):
    pass


class McpClient:
    def __init__(self, settings: Settings, app: Any | None = None) -> None:
        self.settings = settings
        self._app = app
        self._ids = itertools.count(1)

    def _base_url(self) -> str:
        host = self.settings.host
        if host in ("0.0.0.0", "::"):
            host = "127.0.0.1"
        return f"http://{host}:{self.settings.port}"

    async def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.settings.mcp_shared_secret:
            headers["X-MCP-Token"] = self.settings.mcp_shared_secret
        transport: httpx.AsyncBaseTransport | None = None
        base_url = self._base_url()
        if self._app is not None:
            transport = httpx.ASGITransport(app=self._app)
            base_url = "http://mcp.internal"
        timeout = float(self.settings.mcp_timeout_seconds)
        async with httpx.AsyncClient(
            base_url=base_url, transport=transport, timeout=timeout
        ) as client:
            response = await client.post(
                self.settings.mcp_path, json=payload, headers=headers
            )
        if response.status_code >= 400:
            raise McpError(f"MCP HTTP {response.status_code}: {response.text[:300]}")
        data = response.json()
        if "error" in data:
            raise McpError(str(data["error"]))
        return data

    async def list_tools(self) -> list[dict[str, Any]]:
        data = await self._post(
            {"jsonrpc": "2.0", "id": next(self._ids), "method": "tools/list", "params": {}}
        )
        return list((data.get("result") or {}).get("tools") or [])

    async def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        data = await self._post(
            {
                "jsonrpc": "2.0",
                "id": next(self._ids),
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments or {}},
            }
        )
        result = data.get("result") or {}
        if result.get("isError"):
            text = " ".join(
                item.get("text", "") for item in result.get("content", []) if item
            )
            raise McpError(text or "MCP tool error")
        texts = [
            item.get("text", "")
            for item in result.get("content", [])
            if item.get("type") == "text"
        ]
        if not texts:
            return {}
        raw = "\n".join(texts)
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {"text": raw}
        return parsed if isinstance(parsed, dict) else {"data": parsed}
