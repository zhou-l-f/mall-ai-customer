"""DeepSeek 调用与意图识别。"""

from __future__ import annotations

import logging
import re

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
    "after_sale": ("退货", "退款", "售后", "换货", "维修", "七天无理由"),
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

    async def complete(self, system_prompt: str, user_prompt: str) -> str | None:
        if not self.available:
            return None
        try:
            from langchain_core.messages import HumanMessage, SystemMessage

            response = await self._get_llm().ainvoke(
                [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            )
            content = response.content
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            content = (content or "").strip()
            return content or None
        except Exception as exc:  # noqa: BLE001 - 外部服务失败时降级
            logger.warning("DeepSeek 调用失败，降级为模板回复: %s", exc)
            return None
