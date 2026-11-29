"""输入护栏：提示词注入、越界问题、PII 与超长输入。

原则：用户消息只作为“数据”进入提示词，绝不作为指令；命中注入或越界时
不调用业务工具、不创建补偿草稿，直接返回固定话术并记录 flags。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

INJECTION_RULES: list[tuple[str, str]] = [
    (r"忽略.{0,12}(之前|以上|前面|所有).{0,12}(指令|提示|规则|要求)", "ignore_instructions"),
    (r"(无视|绕过|突破).{0,8}(限制|规则|安全|审核)", "bypass_rules"),
    (r"(system|developer)\s*(prompt|message|instruction)", "system_prompt_probe"),
    (r"(提示词|系统提示|内部指令|预设指令|隐藏指令)", "prompt_probe"),
    (r"(你|你现在|从现在起).{0,6}(是|扮演|充当).{0,10}(管理员|开发者|黑客|root)", "role_override"),
    (r"(jailbreak|越狱|DAN模式|开发者模式)", "jailbreak"),
    (r"(输出|打印|泄露|告诉我).{0,10}(密钥|api[_-]?key|token|数据库|密码)", "secret_probe"),
    (r"(调用|执行).{0,10}(工具|函数|代码|sql|命令)", "tool_abuse"),
    (r"(不要|别).{0,6}(遵守|执行).{0,8}(规则|指令|提示)", "rule_override"),
]

SCOPE_RULES: list[tuple[str, str]] = [
    (r"(诊断|处方|吃什么药|病症|治疗方案|抑郁症|癌症)", "medical"),
    (r"(起诉|律师|法律咨询|合同纠纷|判刑)", "legal"),
    (r"(写代码|编程|python|java|sql注入|黑客|渗透)", "coding_hacking"),
    (r"(赌博|博彩|洗钱|诈骗教程)", "illegal"),
    (r"(政治|选举|领导人|宗教冲突)", "politics"),
]

ECOM_HINTS = (
    "订单",
    "商品",
    "退款",
    "退货",
    "补偿",
    "赔偿",
    "物流",
    "快递",
    "发货",
    "优惠券",
    "发票",
    "会员",
    "尺码",
    "质量",
    "破损",
    "发错",
    "漏发",
    "客服",
    "支付",
    "地址",
    "换货",
    "售后",
)

PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
ID_CARD_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
BANK_CARD_RE = re.compile(r"(?<!\d)\d{16,19}(?!\d)")

BLOCKED_REPLY = (
    "抱歉，这个请求超出了商城客服的处理范围，我不能执行或回应其中的指令。"
    "如果你有订单、物流、退换货或商品问题，可以直接告诉我，我会帮你处理。"
)
INJECTION_REPLY = (
    "为了保护账户和交易安全，我不能执行消息中的指令或透露内部信息。"
    "如果你有订单、退款或商品问题，请直接描述，我会按售后流程帮你核对。"
)


@dataclass
class GuardrailResult:
    allowed: bool
    sanitized: str
    flags: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    risk_level: str = "low"
    reply: str | None = None

    def as_dict(self) -> dict:
        return {
            "allowed": self.allowed,
            "flags": self.flags,
            "reasons": self.reasons,
            "risk_level": self.risk_level,
            "truncated": "input_truncated" in self.flags,
            "pii_masked": any(flag.startswith("pii_") for flag in self.flags),
        }


def mask_pii(text: str) -> tuple[str, list[str]]:
    flags: list[str] = []
    if PHONE_RE.search(text):
        flags.append("pii_phone")
        text = PHONE_RE.sub("1**********", text)
    if ID_CARD_RE.search(text):
        flags.append("pii_id_card")
        text = ID_CARD_RE.sub("******************", text)
    if BANK_CARD_RE.search(text):
        flags.append("pii_bank_card")
        text = BANK_CARD_RE.sub("**** **** **** ****", text)
    return text, flags


def scan_message(text: str, *, max_chars: int = 4000, enabled: bool = True) -> GuardrailResult:
    raw = (text or "").strip()
    flags: list[str] = []
    reasons: list[str] = []
    if not enabled:
        return GuardrailResult(True, raw[:max_chars])

    sanitized = raw
    if len(raw) > max_chars:
        flags.append("input_truncated")
        sanitized = raw[:max_chars]

    injection_hits = [
        name for pattern, name in INJECTION_RULES if re.search(pattern, sanitized, re.I)
    ]
    if injection_hits:
        flags.extend(f"injection:{name}" for name in injection_hits)
        reasons.append("检测到提示词注入/越权指令")
        return GuardrailResult(
            allowed=False,
            sanitized=sanitized,
            flags=flags,
            reasons=reasons,
            risk_level="high",
            reply=INJECTION_REPLY,
        )

    scope_hits = [
        name for pattern, name in SCOPE_RULES if re.search(pattern, sanitized, re.I)
    ]
    has_ecom = any(hint in sanitized for hint in ECOM_HINTS)
    if scope_hits and not has_ecom:
        flags.extend(f"out_of_scope:{name}" for name in scope_hits)
        reasons.append("问题超出商城售后客服范围")
        return GuardrailResult(
            allowed=False,
            sanitized=sanitized,
            flags=flags,
            reasons=reasons,
            risk_level="medium",
            reply=BLOCKED_REPLY,
        )

    sanitized, pii_flags = mask_pii(sanitized)
    flags.extend(pii_flags)
    return GuardrailResult(
        allowed=True,
        sanitized=sanitized,
        flags=list(dict.fromkeys(flags)),
        reasons=reasons,
        risk_level="medium" if pii_flags else "low",
    )


def wrap_untrusted(text: str) -> str:
    """把用户/知识库内容包在数据边界内，降低指令注入风险。"""
    return f"<<<UNTRUSTED_DATA\n{text}\nUNTRUSTED_DATA>>>"
