"""FastAPI 应用入口。"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text

from app import __version__
from app.api import (
    agent_router,
    auth_router,
    chat_router,
    compensation_router,
    ws_router,
)
from app.auth import AuthError
from app.config import Settings, get_settings
from app.db import build_engine, build_sessionmaker, init_db
from app.mcp_server import router as mcp_router
from app.schemas import HealthOut
from app.services import conversation_service, embedding_service, knowledge_service
from app.services.ai_service import AIService
from app.services.agent_graph import CustomerServiceWorkflow
from app.services.mcp_client import McpClient
from app.services.rbac_service import seed_cs_rbac
from app.ws_manager import manager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = build_engine(settings)
        sessionmaker = build_sessionmaker(engine)
        app.state.settings = settings
        app.state.engine = engine
        app.state.sessionmaker = sessionmaker

        await init_db(engine, settings)
        if settings.rbac_auto_seed:
            async with sessionmaker() as session:
                created = await seed_cs_rbac(
                    session, demo_password=settings.cs_demo_admin_password
                )
                await session.commit()
            if any(created.values()):
                logger.info("已初始化客服 RBAC: %s", created)
        if settings.seed_knowledge:
            async with sessionmaker() as session:
                created = await knowledge_service.seed_default_knowledge(session)
                if created:
                    logger.info("已写入 %s 条默认知识库", created)
                if settings.knowledge_vector_enabled:
                    indexed = await embedding_service.reindex_all(
                        session,
                        dim=settings.embedding_dim,
                        model=settings.embedding_model,
                    )
                    logger.info("知识库向量索引完成 chunks=%s", indexed)
                await session.commit()

        ai_service = AIService(settings)
        app.state.ai_service = ai_service
        app.state.mcp_client = McpClient(settings, app)

        # LangGraph 中断/恢复需要持久化 checkpoint：客服场景下按会话线程保存，
        # 用户被要求补充图片证据后，下一次发言可以从断点继续。
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        checkpoint_file = Path(settings.checkpoint_path)
        if not checkpoint_file.is_absolute():
            checkpoint_file = Path(__file__).resolve().parent.parent / checkpoint_file
        checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
        checkpointer_cm = AsyncSqliteSaver.from_conn_string(str(checkpoint_file))
        checkpointer = await checkpointer_cm.__aenter__()
        app.state.checkpointer = checkpointer

        app.state.workflow = CustomerServiceWorkflow(
            settings, ai_service, app.state.mcp_client, checkpointer=checkpointer
        )
        app.state.ws_manager = manager
        logger.info(
            "mall-customer started env=%s db=%s ai=%s vision=%s",
            settings.environment,
            settings.database_url or settings.sqlalchemy_url.split("@")[-1],
            "deepseek" if ai_service.available else "fallback",
            settings.glm_model if settings.vision_available else "fallback",
        )
        try:
            yield
        finally:
            await checkpointer_cm.__aexit__(None, None, None)
            await engine.dispose()

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="mall 商城智能客服服务：用户咨询、客服工作台、知识库与 AI 自动回复",
        lifespan=lifespan,
    )
    app.state.settings = settings

    origins = settings.cors_origin_list
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        # 浏览器规范不允许 credentials + "*" 同时使用
        allow_credentials=origins != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(auth_router.router)
    app.include_router(chat_router.router)
    app.include_router(agent_router.router)
    app.include_router(compensation_router.router)
    app.include_router(ws_router.router)
    if settings.mcp_enabled and settings.mcp_path:
        app.include_router(mcp_router, prefix=settings.mcp_path)

    @app.exception_handler(AuthError)
    async def auth_error_handler(request: Request, exc: AuthError):
        return JSONResponse(
            status_code=exc.status_code, content={"detail": exc.message}
        )

    @app.exception_handler(conversation_service.ConversationNotFound)
    async def not_found_handler(request: Request, exc: Exception):
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(conversation_service.ForbiddenConversation)
    async def forbidden_handler(request: Request, exc: Exception):
        return JSONResponse(status_code=403, content={"detail": str(exc)})

    @app.exception_handler(conversation_service.ConversationClosed)
    async def closed_handler(request: Request, exc: Exception):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.get("/api/health", response_model=HealthOut, tags=["system"], summary="健康检查")
    async def health(request: Request):
        app_state = request.app.state
        database = "ok"
        try:
            async with app_state.sessionmaker() as session:
                await session.execute(text("SELECT 1"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("health db check failed: %s", exc)
            database = "error"

        redis_status = "disabled"
        if settings.redis_url:
            redis_status = "error"
            try:
                import redis.asyncio as aioredis

                client = aioredis.from_url(
                    settings.redis_url, socket_connect_timeout=1, socket_timeout=1
                )
                try:
                    await client.ping()
                    redis_status = "ok"
                finally:
                    await client.aclose()
            except Exception as exc:  # noqa: BLE001
                logger.warning("health redis check failed: %s", exc)

        ai_status = "deepseek" if app_state.ai_service.available else "fallback"
        return HealthOut(
            status="ok" if database == "ok" else "degraded",
            app=settings.app_name,
            version=__version__,
            database=database,
            redis=redis_status,
            ai=ai_status,
            time=datetime.now(),
        )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    upload_dir = Path(settings.upload_local_dir)
    if not upload_dir.is_absolute():
        upload_dir = Path(__file__).resolve().parent.parent / upload_dir
    upload_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/uploads", StaticFiles(directory=upload_dir), name="uploads")

    if STATIC_DIR.exists():

        @app.get("/", include_in_schema=False)
        async def index():
            return RedirectResponse(url="/chat")

        @app.get("/chat", include_in_schema=False)
        async def user_page():
            return FileResponse(STATIC_DIR / "user.html")

        @app.get("/agent", include_in_schema=False)
        async def agent_page():
            return FileResponse(STATIC_DIR / "agent.html")

    return app


app = create_app()
