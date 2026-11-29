"""本地向量化与向量知识库检索。

设计取舍：
- 不引入 torch/onnx 等大依赖，默认使用 hashing embedding（字符 1-3 gram + 英文词），
  512 维、带符号哈希、L2 归一化。对中文客服知识库足够做近义/关键词召回。
- 向量保存在 MySQL/SQLite 的 JSON 列中，检索在应用侧做余弦相似度；当前知识库规模
  很小，这样部署最简单。后续可替换成任意向量数据库，接口保持不变。
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Knowledge, KnowledgeVector, now

_WORD_RE = re.compile(r"[a-z0-9]{2,}")


def _features(text: str) -> list[tuple[str, float]]:
    normalized = re.sub(r"\s+", "", (text or "").lower())
    if not normalized:
        return []
    features: list[tuple[str, float]] = []
    # 单字权重低，二元/三元组更能表达中文短语
    features.extend((ch, 0.3) for ch in normalized)
    features.extend(
        (normalized[i : i + 2], 1.0) for i in range(max(0, len(normalized) - 1))
    )
    features.extend(
        (normalized[i : i + 3], 1.3) for i in range(max(0, len(normalized) - 2))
    )
    features.extend((word, 1.5) for word in _WORD_RE.findall(normalized))
    return features


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    index = int.from_bytes(digest[:4], "big") % dim
    sign = 1.0 if digest[4] & 1 else -1.0
    return index, sign


def embed_text(text: str, dim: int = 512) -> list[float]:
    """返回 L2 归一化的稀疏哈希向量（以稠密 list 表示）。"""
    vector = [0.0] * dim
    for feature, weight in _features(text):
        index, sign = _hash_feature(feature, dim)
        vector[index] += sign * weight
    norm = math.sqrt(sum(value * value for value in vector))
    if norm <= 1e-12:
        return vector
    return [round(value / norm, 8) for value in vector]


def cosine(left: Iterable[float], right: Iterable[float]) -> float:
    a = list(left)
    b = list(right)
    if not a or not b or len(a) != len(b):
        return 0.0
    return float(sum(x * y for x, y in zip(a, b)))


def split_chunks(text: str, size: int = 240, overlap: int = 40) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    chunks: list[str] = []
    step = max(1, size - overlap)
    for start in range(0, len(text), step):
        chunk = text[start : start + size].strip()
        if chunk:
            chunks.append(chunk)
        if start + size >= len(text):
            break
    return chunks


def _source_text(entry: Knowledge) -> str:
    return "\n".join(
        filter(
            None,
            [
                f"标题：{entry.title}",
                f"分类：{entry.category}",
                f"问题：{entry.question}",
                f"关键词：{entry.keywords or ''}",
                f"答案：{entry.answer}",
            ],
        )
    )


async def index_knowledge(
    session: AsyncSession, entry: Knowledge, *, dim: int = 512, model: str = "local-hash-v1"
) -> int:
    """重建单条知识的向量块，返回块数量。"""
    await session.execute(
        delete(KnowledgeVector).where(KnowledgeVector.knowledge_id == entry.id)
    )
    chunks = split_chunks(_source_text(entry))
    for index, chunk in enumerate(chunks):
        session.add(
            KnowledgeVector(
                knowledge_id=entry.id,
                chunk_index=index,
                content=chunk,
                embedding=embed_text(chunk, dim),
                dim=dim,
                model=model,
                content_hash=hashlib.sha256(chunk.encode("utf-8")).hexdigest(),
                created_at=now(),
            )
        )
    await session.flush()
    return len(chunks)


async def delete_knowledge_vectors(session: AsyncSession, knowledge_id: int) -> None:
    await session.execute(
        delete(KnowledgeVector).where(KnowledgeVector.knowledge_id == knowledge_id)
    )
    await session.flush()


async def reindex_all(
    session: AsyncSession, *, dim: int = 512, model: str = "local-hash-v1"
) -> int:
    entries = (
        await session.execute(select(Knowledge).order_by(Knowledge.id))
    ).scalars().all()
    total = 0
    for entry in entries:
        total += await index_knowledge(session, entry, dim=dim, model=model)
    await session.flush()
    return total


async def vector_search(
    session: AsyncSession,
    query: str,
    *,
    limit: int = 5,
    min_score: float = 0.12,
    dim: int = 512,
) -> list[tuple[Knowledge, float, str]]:
    """返回 (知识, 余弦分, 命中块)。"""
    query_vector = embed_text(query, dim)
    rows = (
        await session.execute(
            select(KnowledgeVector, Knowledge)
            .join(Knowledge, Knowledge.id == KnowledgeVector.knowledge_id)
            .where(Knowledge.enabled.is_(True))
        )
    ).all()
    best: dict[int, tuple[Knowledge, float, str]] = {}
    for vector_row, entry in rows:
        embedding = vector_row.embedding or []
        score = cosine(query_vector, embedding)
        if score < min_score:
            continue
        previous = best.get(entry.id)
        if previous is None or score > previous[1]:
            best[entry.id] = (entry, score, vector_row.content)
    ranked = sorted(best.values(), key=lambda item: item[1], reverse=True)
    return ranked[:limit]


async def vector_stats(session: AsyncSession, *, dim: int = 512) -> dict:
    knowledge_total = (
        await session.execute(select(func.count(Knowledge.id)))
    ).scalar_one()
    vector_total = (
        await session.execute(select(func.count(KnowledgeVector.id)))
    ).scalar_one()
    stale = (
        await session.execute(
            select(func.count(Knowledge.id))
            .select_from(
                Knowledge.__table__.outerjoin(
                    KnowledgeVector.__table__,
                    Knowledge.__table__.c.id == KnowledgeVector.__table__.c.knowledge_id,
                )
            )
            .where(KnowledgeVector.id.is_(None))
        )
    ).scalar_one()
    model = (
        await session.execute(select(KnowledgeVector.model).limit(1))
    ).scalar_one_or_none()
    return {
        "enabled": True,
        "knowledge_total": int(knowledge_total),
        "vector_total": int(vector_total),
        "stale_knowledge": int(stale),
        "dim": dim,
        "model": model or "local-hash-v1",
    }
