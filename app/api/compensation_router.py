"""客服侧补偿审核与 AI 轨迹查询。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import Principal, get_cs_agent
from app.db import get_session
from app.models import AiRun
from app.schemas import (
    AiRunOut,
    CompensationOut,
    CompensationReview,
    VectorSearchResult,
)
from app.services import compensation_service, embedding_service, knowledge_service

router = APIRouter(prefix="/api/agent", tags=["补偿与 AI 轨迹"])


@router.get("/compensation")
async def list_compensation(
    status: str | None = Query(default=None),
    keyword: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
) -> dict:
    items, total = await compensation_service.list_requests(
        session, status=status, keyword=keyword, page=page, page_size=page_size
    )
    return {
        "items": [CompensationOut.model_validate(item) for item in items],
        "total": total,
        "page": page,
        "page_size": page_size,
    }


@router.get("/compensation/{request_id}", response_model=CompensationOut)
async def get_compensation(
    request_id: int,
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
) -> CompensationOut:
    entry = await compensation_service.get_request(session, request_id)
    if not entry:
        raise HTTPException(status_code=404, detail="补偿申请不存在")
    return CompensationOut.model_validate(entry)


@router.post("/compensation/{request_id}/review", response_model=CompensationOut)
async def review_compensation(
    request_id: int,
    payload: CompensationReview,
    request: Request,
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
) -> CompensationOut:
    entry = await compensation_service.get_request(session, request_id)
    if not entry:
        raise HTTPException(status_code=404, detail="补偿申请不存在")
    try:
        entry = await compensation_service.review_request(
            session,
            entry,
            payload,
            reviewer_id=principal.id,
            reviewer_name=principal.display_name,
            settings=request.app.state.settings,
        )
    except ValueError as exc:
        await session.rollback()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await session.commit()
    await session.refresh(entry)
    return CompensationOut.model_validate(entry)


@router.get("/ai-runs")
async def list_ai_runs(
    conversation_id: int | None = Query(default=None),
    success: bool | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
) -> dict:
    conditions = []
    if conversation_id is not None:
        conditions.append(AiRun.conversation_id == conversation_id)
    if success is not None:
        conditions.append(AiRun.success == success)
    count_stmt = select(func.count(AiRun.id))
    base = select(AiRun)
    for condition in conditions:
        count_stmt = count_stmt.where(condition)
        base = base.where(condition)
    total = int((await session.execute(count_stmt)).scalar_one())
    rows = (
        await session.execute(
            base.order_by(AiRun.created_at.desc(), AiRun.id.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
    ).scalars().all()
    return {
        "items": [AiRunOut.model_validate(row) for row in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
    }


@router.get("/ai-runs/trace/{trace_id}", response_model=AiRunOut)
async def get_ai_run_by_trace(
    trace_id: str,
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
) -> AiRunOut:
    entry = (
        await session.execute(select(AiRun).where(AiRun.trace_id == trace_id))
    ).scalars().first()
    if not entry:
        raise HTTPException(status_code=404, detail="AI 运行记录不存在")
    return AiRunOut.model_validate(entry)


@router.get("/ai-runs/{run_id}", response_model=AiRunOut)
async def get_ai_run(
    run_id: int,
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
) -> AiRunOut:
    entry = await session.get(AiRun, run_id)
    if not entry:
        raise HTTPException(status_code=404, detail="AI 运行记录不存在")
    return AiRunOut.model_validate(entry)


# ---------------------------------------------------------------------------
# 向量知识库管理
# ---------------------------------------------------------------------------
@router.get("/vector/stats")
async def vector_stats(
    request: Request,
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
) -> dict:
    settings = request.app.state.settings
    stats = await embedding_service.vector_stats(
        session, dim=settings.embedding_dim
    )
    stats["enabled"] = settings.knowledge_vector_enabled
    stats["min_score"] = settings.vector_min_score
    return stats


@router.post("/vector/reindex")
async def vector_reindex(
    request: Request,
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
) -> dict:
    settings = request.app.state.settings
    count = await embedding_service.reindex_all(
        session, dim=settings.embedding_dim, model=settings.embedding_model
    )
    await session.commit()
    return {"indexed_chunks": count, "model": settings.embedding_model}


@router.post("/vector/knowledge/{knowledge_id}/reindex")
async def vector_reindex_one(
    knowledge_id: int,
    request: Request,
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
) -> dict:
    entry = await knowledge_service.get_knowledge(session, knowledge_id)
    if not entry:
        raise HTTPException(status_code=404, detail="知识不存在")
    settings = request.app.state.settings
    count = await embedding_service.index_knowledge(
        session, entry, dim=settings.embedding_dim, model=settings.embedding_model
    )
    await session.commit()
    return {"knowledge_id": knowledge_id, "indexed_chunks": count}


@router.get("/vector/search", response_model=VectorSearchResult)
async def vector_search(
    request: Request,
    q: str = Query(min_length=1, max_length=500),
    limit: int = Query(default=5, ge=1, le=20),
    principal: Principal = Depends(get_cs_agent),
    session: AsyncSession = Depends(get_session),
) -> VectorSearchResult:
    settings = request.app.state.settings
    hits = await embedding_service.vector_search(
        session,
        q,
        limit=limit,
        min_score=settings.vector_min_score,
        dim=settings.embedding_dim,
    )
    stats = await embedding_service.vector_stats(
        session, dim=settings.embedding_dim
    )
    return VectorSearchResult(
        query=q,
        items=[
            {
                "knowledge_id": entry.id,
                "title": entry.title,
                "category": entry.category,
                "answer": entry.answer,
                "score": round(score, 4),
                "chunk": chunk,
            }
            for entry, score, chunk in hits
        ],
        stats=stats,
    )
