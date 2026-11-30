"""API 数据模型。"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class PrincipalOut(BaseModel):
    kind: Literal["member", "admin"]
    id: int
    username: str
    nickname: str
    icon: str | None = None
    roles: list[str] = Field(default_factory=list)
    resources: list[str] = Field(default_factory=list)


class ConversationOut(ORMModel):
    id: int
    conversation_no: str
    member_id: int
    member_username: str
    member_nickname: str | None = None
    status: str
    ai_enabled: bool
    assignee_id: int | None = None
    assignee_username: str | None = None
    last_message: str | None = None
    last_message_at: datetime | None = None
    unread_for_member: int = 0
    unread_for_agent: int = 0
    created_at: datetime
    updated_at: datetime
    closed_at: datetime | None = None


class MessageOut(ORMModel):
    id: int
    conversation_id: int
    sender_type: str
    sender_id: int | None = None
    sender_name: str | None = None
    content: str
    content_type: str = "text"
    extra: dict[str, Any] | None = None
    created_at: datetime


class ConversationDetail(BaseModel):
    conversation: ConversationOut
    messages: list[MessageOut]
    member: dict[str, Any] | None = None


class ConversationCreate(BaseModel):
    content: str | None = Field(default=None, max_length=4000)

    @field_validator("content")
    @classmethod
    def _strip(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class MessageCreate(BaseModel):
    content: str = Field(default="", max_length=4000)
    content_type: Literal["text", "image"] = "text"
    # 图片消息：{"url": "...", "width": 800, "height": 600}
    extra: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _validate_message(self) -> "MessageCreate":
        if self.content_type == "image":
            url = str((self.extra or {}).get("url") or "").strip()
            if not url:
                raise ValueError("图片消息缺少图片地址")
            self.content = self.content.strip()
        else:
            self.content = self.content.strip()
            if not self.content:
                raise ValueError("消息内容不能为空")
        return self


class UploadOut(BaseModel):
    url: str
    key: str | None = None
    size: int
    content_type: str
    storage: str | None = None


class AiToggle(BaseModel):
    enabled: bool


class AssignRequest(BaseModel):
    assignee_username: str | None = None


class AiReplyResult(BaseModel):
    conversation_id: int
    message: MessageOut | None = None
    intent: str | None = None
    action: str | None = None
    confidence: float | None = None
    should_handoff: bool = False
    latency_ms: int | None = None


class OrderItemOut(BaseModel):
    product_name: str | None = None
    product_pic: str | None = None
    product_quantity: int | None = None
    product_price: float | None = None
    product_attr: str | None = None


class OrderOut(BaseModel):
    id: int
    order_sn: str
    member_id: int
    member_username: str | None = None
    status: int
    status_text: str
    pay_type: int | None = None
    pay_type_text: str
    total_amount: float | None = None
    pay_amount: float | None = None
    freight_amount: float | None = None
    create_time: datetime | None = None
    payment_time: datetime | None = None
    delivery_time: datetime | None = None
    receive_time: datetime | None = None
    receiver_name: str | None = None
    receiver_phone: str | None = None
    receiver_address: str | None = None
    delivery_company: str | None = None
    delivery_sn: str | None = None
    note: str | None = None
    items: list[OrderItemOut] = Field(default_factory=list)


class KnowledgeCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    category: str = Field(default="通用", max_length=64)
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(min_length=1, max_length=4000)
    keywords: str | None = Field(default=None, max_length=500)
    priority: int = 0
    enabled: bool = True


class KnowledgeUpdate(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    category: str | None = Field(default=None, max_length=64)
    question: str | None = Field(default=None, max_length=2000)
    answer: str | None = Field(default=None, max_length=4000)
    keywords: str | None = Field(default=None, max_length=500)
    priority: int | None = None
    enabled: bool | None = None


class KnowledgeOut(ORMModel):
    id: int
    title: str
    category: str
    question: str
    answer: str
    keywords: str | None = None
    priority: int
    enabled: bool
    created_at: datetime
    updated_at: datetime


class AgentStats(BaseModel):
    open_conversations: int
    waiting_conversations: int
    closed_today: int
    unread_messages: int
    ai_replies_today: int
    online_agents: int = 0


class HealthOut(BaseModel):
    status: str
    app: str
    version: str
    database: str
    redis: str
    ai: str
    time: datetime


class CompensationOut(ORMModel):
    id: int
    trace_id: str | None = None
    conversation_id: int
    message_id: int | None = None
    member_id: int
    order_id: int | None = None
    order_sn: str | None = None
    issue_type: str
    issue_summary: str
    evidence: str | None = None
    confidence: float
    proposed_type: str
    proposed_amount: float | None = None
    reason: str | None = None
    risk_flags: list[Any] = Field(default_factory=list)
    status: str
    reviewed_by: int | None = None
    reviewed_by_name: str | None = None
    review_note: str | None = None
    final_type: str | None = None
    final_amount: float | None = None
    created_at: datetime
    reviewed_at: datetime | None = None

    @field_validator("risk_flags", mode="before")
    @classmethod
    def _risk_flags_default(cls, value: Any) -> list[Any]:
        return value or []


class CompensationReview(BaseModel):
    status: Literal["approved", "rejected"]
    final_type: Literal[
        "partial_refund", "full_refund_return", "replacement", "none"
    ] | None = None
    final_amount: float | None = Field(default=None, ge=0)
    review_note: str | None = Field(default=None, max_length=2000)


class VectorSearchHit(BaseModel):
    knowledge_id: int
    title: str
    category: str
    answer: str
    score: float
    chunk: str


class VectorSearchResult(BaseModel):
    query: str
    items: list[VectorSearchHit]
    stats: dict[str, Any]


class AiRunOut(ORMModel):
    id: int
    trace_id: str | None = None
    conversation_id: int
    member_id: int
    message_id: int | None = None
    intent: str | None = None
    action: str | None = None
    confidence: float | None = None
    reply: str | None = None
    tool_calls: list[Any] = Field(default_factory=list)
    model: str | None = None
    user_feedback: str | None = None
    normalized: dict[str, Any] | None = None
    trace: dict[str, Any] | None = None
    token_usage: dict[str, Any] | None = None
    guardrail_flags: list[Any] = Field(default_factory=list)
    latency_ms: int | None = None
    success: bool = True
    error: str | None = None
    created_at: datetime

    @field_validator("tool_calls", "guardrail_flags", mode="before")
    @classmethod
    def _list_fields_default(cls, value: Any) -> list[Any]:
        # 历史运行记录可能为 NULL，统一返回空数组避免响应校验失败
        return value or []
