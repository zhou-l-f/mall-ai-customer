"""DeepSeek 调用、意图识别与结构化输出。"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from app.config import Settings

logger = logging.getLogger(__name__)

ORDER_SN_RE = re.compile(r"(?i)\b(?:SK\d{10,}|\d{18,23})\b")
ORDER_SN_AFTER_KEYWORD_RE = re.compile(
    r"(?:订单号|订单编号|order\s*(?:sn|no)?)[:：\s]*([A-Za-z0-9]{8,})", re.I
)

INTENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "human": ("转人工", "人工客服", "找人工", "真人", "投诉", "举报"),
    "order": (
        "订单",
        "物流",
        "快递",
        "发货",
        "到货",
        "签收",
        "配送",
        "运费",
        "快递单号",
    ),
    "after_sale": ("退货", "退款", "售后", "换货", "维修", "七天无理由", "补偿", "赔偿"),
    "payment": ("支付", "付款", "支付宝", "微信支付", "付不了", "扣款"),
    "coupon": ("优惠券", "满减", "折扣", "活动", "抵扣", "用不了"),
    "product": ("商品", "尺码", "尺寸", "库存", "有货", "颜色", "规格", "材质"),
    "invoice": ("发票", "开票", "税号", "抬头"),
    "address": ("收货地址", "改地址", "修改地址", "地址填错", "换地址"),
    "member": ("积分", "会员", "成长值", "等级"),
}


def classify_intent(text: str) -> str:
    text = (text or "").strip()
    for intent, keywords in INTENT_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            return intent
    return "other"


def extract_order_sn(text: str) -> str | None:
    match = ORDER_SN_RE.search(text or "")
    if match:
        return match.group(0).upper()
    match = ORDER_SN_AFTER_KEYWORD_RE.search(text or "")
    if match:
        return match.group(1).upper()
    return None


@dataclass
class LLMResult:
    text: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    model: str | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return bool(self.text) and not self.error


class AIService:
    """对 DeepSeek 的薄封装，未配置 Key 时自动降级为模板回复。"""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._llm = None

    @property
    def available(self) -> bool:
        return bool(self.settings.deepseek_api_key and self.settings.ai_enabled)

    def _get_llm(self):
        if self._llm is None:
            from langchain_openai import ChatOpenAI

            self._llm = ChatOpenAI(
                model=self.settings.deepseek_model,
                api_key=self.settings.deepseek_api_key,
                base_url=self.settings.deepseek_base_url,
                temperature=self.settings.ai_temperature,
                timeout=self.settings.ai_timeout_seconds,
                max_retries=1,
            )
        return self._llm

    async def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> LLMResult:
        """返回文本 + token 用量；失败时返回 error，不抛异常。"""
        if not self.available:
            return LLMResult(error="ai_unavailable", model=self.settings.deepseek_model)
        try:
            from langchain_core.messages import HumanMessage, SystemMessage

            llm = self._get_llm()
            if temperature is not None:
                llm = llm.bind(temperature=temperature)
            if json_mode:
                llm = llm.bind(response_format={"type": "json_object"})
            response = await llm.ainvoke(
                [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            )
            content = response.content
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            text = (content or "").strip() or None
            usage: dict[str, int] = {}
            meta = getattr(response, "usage_metadata", None)
            if isinstance(meta, dict):
                usage = {
                    "input_tokens": int(meta.get("input_tokens") or 0),
                    "output_tokens": int(meta.get("output_tokens") or 0),
                    "total_tokens": int(meta.get("total_tokens") or 0),
                }
            if not usage:
                raw = (getattr(response, "response_metadata", None) or {}).get(
                    "token_usage"
                ) or {}
                if raw:
                    usage = {
                        "input_tokens": int(raw.get("prompt_tokens") or 0),
                        "output_tokens": int(raw.get("completion_tokens") or 0),
                        "total_tokens": int(raw.get("total_tokens") or 0),
                    }
            model = (
                (getattr(response, "response_metadata", None) or {}).get("model_name")
                or self.settings.deepseek_model
            )
            return LLMResult(text=text, usage=usage, model=model)
        except Exception as exc:  # noqa: BLE001 - 外部服务失败时降级
            logger.warning("DeepSeek 调用失败，降级为模板回复: %s", exc)
            return LLMResult(
                error=f"{type(exc).__name__}: {exc}",
                model=self.settings.deepseek_model,
            )

    async def complete(self, system_prompt: str, user_prompt: str) -> str | None:
        result = await self.chat(system_prompt, user_prompt)
        return result.text


def parse_json_object(text: str | None) -> dict[str, Any] | None:
    """从模型输出中提取 JSON 对象，容忍 ```json 围栏与前后说明。"""
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", cleaned, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None
