"""数据库模型。

cs_* 三张表由本服务维护；ums_* / oms_* 只做只读映射，复用 mall 现有数据。
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Numeric,
    String,
    Table,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# SQLite 只有 INTEGER PRIMARY KEY 才会自增，测试环境做类型降级
PKType = BigInteger().with_variant(Integer, "sqlite")


def now() -> datetime:
    """统一使用本地时间，与 mall 现有数据保持一致。"""
    return datetime.now()


class Base(DeclarativeBase):
    pass


class Conversation(Base):
    __tablename__ = "cs_conversation"

    id: Mapped[int] = mapped_column(PKType, primary_key=True, autoincrement=True)
    conversation_no: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    member_id: Mapped[int] = mapped_column(BigInteger, index=True)
    member_username: Mapped[str] = mapped_column(String(64), index=True)
    member_nickname: Mapped[str | None] = mapped_column(String(64), nullable=True)

    status: Mapped[str] = mapped_column(String(16), default="open", index=True)
    ai_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    assignee_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    assignee_username: Mapped[str | None] = mapped_column(String(64), nullable=True)

    last_message: Mapped[str | None] = mapped_column(String(500), nullable=True)
    last_message_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    unread_for_member: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    unread_for_agent: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=now, onupdate=now, nullable=False
    )
    closed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    __table_args__ = (
        Index("idx_cs_conversation_member_status", "member_id", "status"),
    )


class Message(Base):
    __tablename__ = "cs_message"

    id: Mapped[int] = mapped_column(PKType, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("cs_conversation.id", ondelete="CASCADE"), index=True
    )
    # member / agent / ai / system
    sender_type: Mapped[str] = mapped_column(String(16), index=True)
    sender_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    sender_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    content: Mapped[str] = mapped_column(Text)
    content_type: Mapped[str] = mapped_column(String(16), default="text")
    extra: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=now, index=True, nullable=False
    )

    __table_args__ = (
        # 会话消息分页：WHERE conversation_id=? AND id<? ORDER BY id DESC
        Index("idx_cs_message_conversation_id_id", "conversation_id", "id"),
    )


class AiRun(Base):
    __tablename__ = "cs_ai_run"

    id: Mapped[int] = mapped_column(PKType, primary_key=True, autoincrement=True)
    trace_id: Mapped[str | None] = mapped_column(String(36), index=True, nullable=True)
    conversation_id: Mapped[int] = mapped_column(BigInteger, index=True)
    member_id: Mapped[int] = mapped_column(BigInteger, index=True)
    message_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    intent: Mapped[str | None] = mapped_column(String(32), nullable=True)
    action: Mapped[str | None] = mapped_column(String(32), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    reply: Mapped[str | None] = mapped_column(Text, nullable=True)
    tool_calls: Mapped[list | None] = mapped_column(JSON, nullable=True)
    model: Mapped[str | None] = mapped_column(String(64), nullable=True)
    user_feedback: Mapped[str | None] = mapped_column(Text, nullable=True)
    normalized: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    trace: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    token_usage: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    guardrail_flags: Mapped[list | None] = mapped_column(JSON, nullable=True)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    success: Mapped[bool] = mapped_column(Boolean, default=True)
    error: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now, index=True)

    __table_args__ = (
        # AI 轨迹按会话分页：WHERE conversation_id=? ORDER BY created_at DESC, id DESC
        Index("idx_cs_ai_run_conversation_created", "conversation_id", "created_at"),
    )


class Knowledge(Base):
    __tablename__ = "cs_knowledge"

    id: Mapped[int] = mapped_column(PKType, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(200))
    category: Mapped[str] = mapped_column(String(64), default="通用", index=True)
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    keywords: Mapped[str | None] = mapped_column(String(500), nullable=True)
    priority: Mapped[int] = mapped_column(Integer, default=0)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=now, onupdate=now)


class KnowledgeVector(Base):
    """知识库向量块。

    默认使用本地 hashing embedding（无外部模型依赖），embedding 以 JSON 数组保存，
    便于小规模知识库在 Python 侧做余弦检索；数据量大时可平滑替换为向量数据库。
    """

    __tablename__ = "cs_knowledge_vector"

    id: Mapped[int] = mapped_column(PKType, primary_key=True, autoincrement=True)
    knowledge_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("cs_knowledge.id", ondelete="CASCADE"), index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer, default=0)
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list | None] = mapped_column(JSON, nullable=True)
    dim: Mapped[int] = mapped_column(Integer, default=0)
    model: Mapped[str] = mapped_column(String(64), default="local-hash-v1")
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)

    __table_args__ = (
        UniqueConstraint("knowledge_id", "chunk_index", name="uk_cs_kv_knowledge_chunk"),
    )


class CompensationRequest(Base):
    """AI 补偿/退货退款协助申请草稿。

    AI 只能创建 pending_agent_review 草稿，必须由客服人工修改并确认，
    不会直接触发支付或退款。
    """

    __tablename__ = "cs_compensation_request"

    id: Mapped[int] = mapped_column(PKType, primary_key=True, autoincrement=True)
    trace_id: Mapped[str | None] = mapped_column(String(36), index=True, nullable=True)
    conversation_id: Mapped[int] = mapped_column(BigInteger, index=True)
    message_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    member_id: Mapped[int] = mapped_column(BigInteger, index=True)
    order_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    order_sn: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)

    issue_type: Mapped[str] = mapped_column(String(32), default="other")
    issue_summary: Mapped[str] = mapped_column(Text)
    evidence: Mapped[str | None] = mapped_column(Text, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=0)
    proposed_type: Mapped[str] = mapped_column(String(32), default="none")
    proposed_amount: Mapped[Decimal | None] = mapped_column(
        Numeric(10, 2), nullable=True
    )
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    risk_flags: Mapped[list | None] = mapped_column(JSON, nullable=True)

    status: Mapped[str] = mapped_column(
        String(32), default="pending_agent_review", index=True
    )
    reviewed_by: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    reviewed_by_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    review_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    final_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    final_amount: Mapped[Decimal | None] = mapped_column(
        Numeric(10, 2), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now, index=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    __table_args__ = (
        # 审核队列分页：WHERE status=? ORDER BY created_at DESC, id DESC
        Index(
            "idx_cs_compensation_request_status_created",
            "status",
            "created_at",
        ),
    )


# --------------------------------------------------------------------------
# mall 现有表（只读）
# --------------------------------------------------------------------------
mall_metadata = MetaData()

ums_member_table = Table(
    "ums_member",
    mall_metadata,
    Column("id", BigInteger, primary_key=True),
    Column("member_level_id", BigInteger),
    Column("username", String(64)),
    Column("password", String(64)),
    Column("nickname", String(64)),
    Column("phone", String(64)),
    Column("status", Integer),
    Column("create_time", DateTime),
    Column("icon", String(500)),
)

ums_admin_table = Table(
    "ums_admin",
    mall_metadata,
    Column("id", BigInteger, primary_key=True),
    Column("username", String(64)),
    Column("password", String(64)),
    Column("icon", String(500)),
    Column("email", String(100)),
    Column("nick_name", String(200)),
    Column("note", String(500)),
    Column("create_time", DateTime),
    Column("login_time", DateTime),
    Column("status", Integer),
)

ums_role_table = Table(
    "ums_role",
    mall_metadata,
    Column("id", BigInteger, primary_key=True),
    Column("name", String(100)),
    Column("description", String(500)),
    Column("admin_count", Integer),
    Column("create_time", DateTime),
    Column("status", Integer),
    Column("sort", Integer),
)

ums_admin_role_relation_table = Table(
    "ums_admin_role_relation",
    mall_metadata,
    Column("id", BigInteger, primary_key=True),
    Column("admin_id", BigInteger),
    Column("role_id", BigInteger),
)

ums_resource_table = Table(
    "ums_resource",
    mall_metadata,
    Column("id", BigInteger, primary_key=True),
    Column("create_time", DateTime),
    Column("name", String(200)),
    Column("url", String(200)),
    Column("description", String(500)),
    Column("category_id", BigInteger),
)

ums_role_resource_relation_table = Table(
    "ums_role_resource_relation",
    mall_metadata,
    Column("id", BigInteger, primary_key=True),
    Column("role_id", BigInteger),
    Column("resource_id", BigInteger),
)

ums_resource_category_table = Table(
    "ums_resource_category",
    mall_metadata,
    Column("id", BigInteger, primary_key=True),
    Column("create_time", DateTime),
    Column("name", String(200)),
    Column("sort", Integer),
)

oms_order_table = Table(
    "oms_order",
    mall_metadata,
    Column("id", BigInteger, primary_key=True),
    Column("member_id", BigInteger),
    Column("coupon_id", BigInteger),
    Column("order_sn", String(64)),
    Column("create_time", DateTime),
    Column("member_username", String(64)),
    Column("total_amount", Numeric(10, 2)),
    Column("pay_amount", Numeric(10, 2)),
    Column("freight_amount", Numeric(10, 2)),
    Column("promotion_amount", Numeric(10, 2)),
    Column("integration_amount", Numeric(10, 2)),
    Column("coupon_amount", Numeric(10, 2)),
    Column("discount_amount", Numeric(10, 2)),
    Column("pay_type", Integer),
    Column("source_type", Integer),
    Column("status", Integer),
    Column("order_type", Integer),
    Column("delivery_company", String(64)),
    Column("delivery_sn", String(64)),
    Column("receiver_name", String(100)),
    Column("receiver_phone", String(32)),
    Column("receiver_province", String(32)),
    Column("receiver_city", String(32)),
    Column("receiver_region", String(32)),
    Column("receiver_detail_address", String(200)),
    Column("note", String(500)),
    Column("confirm_status", Integer),
    Column("delete_status", Integer),
    Column("payment_time", DateTime),
    Column("delivery_time", DateTime),
    Column("receive_time", DateTime),
    Column("comment_time", DateTime),
    Column("modify_time", DateTime),
)

oms_order_item_table = Table(
    "oms_order_item",
    mall_metadata,
    Column("id", BigInteger, primary_key=True),
    Column("order_id", BigInteger),
    Column("order_sn", String(64)),
    Column("product_id", BigInteger),
    Column("product_pic", String(500)),
    Column("product_name", String(200)),
    Column("product_brand", String(200)),
    Column("product_sku_id", BigInteger),
    Column("product_price", Numeric(10, 2)),
    Column("product_quantity", Integer),
    Column("product_attr", String(500)),
)
