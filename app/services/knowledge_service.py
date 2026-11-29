"""知识库检索与维护。"""

from __future__ import annotations

import re

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Knowledge, now
from app.services import embedding_service

_STRIP_RE = re.compile(r"[\s,，。！？!?、；;：:（）()【】\[\]\"'“”‘’·]+")


def normalize(text: str) -> str:
    return _STRIP_RE.sub("", (text or "").lower())


def tokens(text: str) -> set[str]:
    """中文用二元组、英文/数字用整词，做一个轻量关键词召回。"""
    normalized = normalize(text)
    if not normalized:
        return set()
    result: set[str] = set(re.findall(r"[a-z0-9]{2,}", normalized))
    if len(normalized) == 1:
        result.add(normalized)
    else:
        result.update(normalized[i : i + 2] for i in range(len(normalized) - 1))
    return result


def _keyword_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in re.split(r"[,，、;；|/\s]+", raw) if part.strip()]


DEFAULT_KNOWLEDGE: list[dict] = [
    {
        "title": "七天无理由退货",
        "category": "售后",
        "question": "商品支持七天无理由退货吗？怎么申请退货？",
        "answer": (
            "商城支持七天无理由退货：签收后 7 天内，商品未使用、不影响二次销售即可申请。"
            "请在“我的订单”中找到对应订单，点击“申请售后/退货退款”，选择退货原因并提交，"
            "审核通过后按页面提示寄回商品。运费规则以售后页面说明为准。"
        ),
        "keywords": "退货,退款,售后,七天无理由,退换货",
        "priority": 10,
    },
    {
        "title": "退款到账时间",
        "category": "售后",
        "question": "退款多久能到账？",
        "answer": (
            "退货审核通过并收到退回商品后，退款会在 1-3 个工作日内原路退回。"
            "支付宝/微信一般实时到账，银行卡可能延迟 1-7 个工作日，具体以支付渠道为准。"
        ),
        "keywords": "退款,到账,退款时间,原路退回",
        "priority": 8,
    },
    {
        "title": "发货时间",
        "category": "物流",
        "question": "下单后多久发货？",
        "answer": (
            "现货商品通常在付款后 48 小时内发货；预售商品以商品详情页标注的发货时间为准。"
            "发货后可在“我的订单”中查看物流单号。"
        ),
        "keywords": "发货,发货时间,多久发货,预售",
        "priority": 9,
    },
    {
        "title": "物流查询",
        "category": "物流",
        "question": "怎么查询物流信息？",
        "answer": (
            "进入“我的订单”，找到已发货订单，点击“查看物流”即可看到快递公司和物流轨迹；"
            "也可以把订单号发给我，我帮你查询订单状态。"
        ),
        "keywords": "物流,快递,物流信息,快递单号,查询物流",
        "priority": 8,
    },
    {
        "title": "优惠券使用规则",
        "category": "优惠",
        "question": "优惠券怎么使用？为什么用不了？",
        "answer": (
            "下单结算页会自动展示可用优惠券，勾选即可抵扣。优惠券通常有使用门槛、"
            "有效期和商品范围限制；若未展示，请检查是否满足门槛、是否过期、"
            "以及商品是否参与活动。"
        ),
        "keywords": "优惠券,满减,折扣,用不了,抵扣",
        "priority": 7,
    },
    {
        "title": "支付方式",
        "category": "支付",
        "question": "支持哪些支付方式？",
        "answer": "目前支持支付宝和微信支付。下单后在收银台选择对应方式完成付款即可。",
        "keywords": "支付,付款,支付宝,微信,支付方式",
        "priority": 6,
    },
    {
        "title": "发票申请",
        "category": "发票",
        "question": "可以开发票吗？怎么开？",
        "answer": (
            "支持开具电子发票。下单时可在结算页填写发票抬头和税号，"
            "已完成订单可在订单详情页申请补开。电子发票会发送到预留邮箱。"
        ),
        "keywords": "发票,开票,电子发票,抬头,税号",
        "priority": 6,
    },
    {
        "title": "修改收货地址",
        "category": "订单",
        "question": "下单后还能修改收货地址吗？",
        "answer": (
            "未发货订单可以联系客服修改收货地址；已发货订单无法修改，"
            "建议联系快递员协商改派或拒收后重新下单。"
        ),
        "keywords": "地址,修改地址,收货地址,改地址",
        "priority": 7,
    },
    {
        "title": "尺码与商品咨询",
        "category": "商品",
        "question": "商品尺码怎么选？有货吗？",
        "answer": (
            "商品详情页提供尺码表和库存信息，建议结合身高体重参考尺码表选择。"
            "如仍不确定，可以把商品名称发给我，我帮你确认。"
        ),
        "keywords": "尺码,尺寸,库存,有货,颜色,规格",
        "priority": 5,
    },
    {
        "title": "会员积分",
        "category": "会员",
        "question": "积分怎么获得和使用？",
        "answer": (
            "购物、评价等行为可获得积分，积分可在结算时抵扣或参与积分兑换活动。"
            "具体比例和有效期以会员中心页面为准。"
        ),
        "keywords": "积分,会员,成长值,兑换",
        "priority": 5,
    },
    {
        "title": "转人工客服",
        "category": "通用",
        "question": "怎么联系人工客服？",
        "answer": "已为你记录转人工请求，人工客服会尽快接入。你也可以继续描述问题，我会先帮你查询。",
        "keywords": "人工,人工客服,转人工,投诉,客服",
        "priority": 4,
    },
]


async def seed_default_knowledge(session: AsyncSession) -> int:
    existing = (await session.execute(select(Knowledge.id).limit(1))).first()
    if existing:
        return 0
    for item in DEFAULT_KNOWLEDGE:
        session.add(Knowledge(**item, enabled=True, created_at=now(), updated_at=now()))
    await session.flush()
    return len(DEFAULT_KNOWLEDGE)


def score_entry(query: str, entry: Knowledge) -> float:
    qn = normalize(query)
    if not qn:
        return 0.0
    qtokens = tokens(query)
    text_tokens = tokens(
        " ".join(filter(None, [entry.title, entry.question, entry.keywords or "", entry.answer[:100]]))
    )
    overlap = len(qtokens & text_tokens)
    score = overlap * 1.5

    question_norm = normalize(entry.question)
    if question_norm and question_norm in qn:
        score += 6
    elif len(qn) >= 3 and qn in question_norm:
        score += 4

    for keyword in _keyword_list(entry.keywords):
        kn = normalize(keyword)
        if kn and kn in qn:
            score += 4.0
    score += min(entry.priority or 0, 10) * 0.1
    return round(score, 2)


async def search_knowledge(
    session: AsyncSession,
    query: str,
    *,
    limit: int = 3,
    threshold: float = 3.0,
    use_vector: bool = True,
    dim: int = 512,
    vector_min_score: float = 0.12,
) -> list[tuple[Knowledge, float]]:
    entries = (
        await session.execute(select(Knowledge).where(Knowledge.enabled.is_(True)))
    ).scalars().all()
    scored = [(entry, score_entry(query, entry)) for entry in entries]
    merged: dict[int, tuple[Knowledge, float]] = {
        entry.id: (entry, score) for entry, score in scored if score >= threshold
    }

    if use_vector:
        for entry, similarity, _chunk in await embedding_service.vector_search(
            session, query, limit=max(limit * 2, 5), min_score=vector_min_score, dim=dim
        ):
            vector_score = round(2.8 + similarity * 5.0, 2)
            previous = merged.get(entry.id)
            if previous is None or vector_score > previous[1]:
                merged[entry.id] = (entry, vector_score)

    ranked = sorted(
        merged.values(), key=lambda item: (item[1], item[0].priority or 0), reverse=True
    )
    return ranked[:limit]


# ----------------------------------------------------------------------
# 管理端 CRUD
# ----------------------------------------------------------------------
async def list_knowledge(
    session: AsyncSession,
    *,
    keyword: str | None = None,
    category: str | None = None,
    enabled: bool | None = None,
    page: int = 1,
    page_size: int = 20,
) -> tuple[list[Knowledge], int]:
    conditions = []
    if category:
        conditions.append(Knowledge.category == category)
    if enabled is not None:
        conditions.append(Knowledge.enabled.is_(enabled))
    if keyword:
        like = f"%{keyword.strip()}%"
        conditions.append(
            or_(
                Knowledge.title.like(like),
                Knowledge.question.like(like),
                Knowledge.answer.like(like),
                Knowledge.keywords.like(like),
            )
        )

    count_stmt = select(func.count(Knowledge.id))
    base = select(Knowledge)
    for cond in conditions:
        count_stmt = count_stmt.where(cond)
        base = base.where(cond)
    total = int((await session.execute(count_stmt)).scalar_one())
    rows = (
        await session.execute(
            base.order_by(Knowledge.priority.desc(), Knowledge.id.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
    ).scalars().all()
    return list(rows), total


async def get_knowledge(session: AsyncSession, knowledge_id: int) -> Knowledge | None:
    return await session.get(Knowledge, knowledge_id)


async def create_knowledge(
    session: AsyncSession, data, *, dim: int = 512, model: str = "local-hash-v1"
) -> Knowledge:
    entry = Knowledge(
        title=data.title,
        category=data.category,
        question=data.question,
        answer=data.answer,
        keywords=data.keywords,
        priority=data.priority,
        enabled=data.enabled,
        created_at=now(),
        updated_at=now(),
    )
    session.add(entry)
    await session.flush()
    await embedding_service.index_knowledge(session, entry, dim=dim, model=model)
    return entry


async def update_knowledge(
    session: AsyncSession,
    entry: Knowledge,
    data,
    *,
    dim: int = 512,
    model: str = "local-hash-v1",
) -> Knowledge:
    values = data.model_dump(exclude_unset=True)
    for field, value in values.items():
        setattr(entry, field, value)
    entry.updated_at = now()
    await session.flush()
    await embedding_service.index_knowledge(session, entry, dim=dim, model=model)
    return entry


async def delete_knowledge(session: AsyncSession, entry: Knowledge) -> None:
    await embedding_service.delete_knowledge_vectors(session, entry.id)
    await session.delete(entry)
    await session.flush()
