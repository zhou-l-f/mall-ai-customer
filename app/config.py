"""服务配置。

所有配置都可以通过环境变量覆盖；默认值与 mall_backend 中 mall-portal /
mall-admin 的 JWT 配置保持一致，因此可以直接复用现有登录 Token。
"""

from __future__ import annotations

from functools import lru_cache
from urllib.parse import quote_plus

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    # ---- 应用 ----
    app_name: str = "mall-customer"
    environment: str = "dev"
    debug: bool = False
    host: str = "127.0.0.1"
    port: int = 8090
    cors_origins: str = "*"

    # ---- 数据库 ----
    # 直接传入完整 URL 时优先使用；否则由下面的 MySQL 配置拼接。
    database_url: str | None = None
    db_host: str = "127.0.0.1"
    db_port: int = 3306
    db_user: str = "root"
    db_password: str = Field(
        default="",
        validation_alias=AliasChoices("DB_PASSWORD", "MALL_DB_PASSWORD"),
    )
    db_name: str = "mall"
    db_pool_size: int = 10
    db_max_overflow: int = 20
    db_echo: bool = False
    # 仅测试使用：在 SQLite 中自动创建 mall 的只读表
    auto_create_mall_tables: bool = False

    # ---- Redis ----
    redis_url: str = "redis://127.0.0.1:6379/0"

    # ---- 与 mall-security 共享的 JWT 配置 ----
    jwt_member_secret: str = "mall-portal-secret"
    jwt_admin_secret: str = "mall-admin-secret"
    jwt_token_header: str = "Authorization"
    jwt_token_head: str = "Bearer "
    jwt_clock_skew_seconds: int = 60

    # ---- 智能客服 ----
    ai_enabled: bool = True
    deepseek_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("DEEPSEEK_API_KEY_MALL", "DEEPSEEK_API_KEY"),
    )
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-chat"
    ai_temperature: float = 0.3
    ai_timeout_seconds: int = 40
    ai_max_history: int = 10
    knowledge_score_threshold: float = 3.0
    seed_knowledge: bool = True

    # ---- 静态演示页 ----
    static_dir: str = "app/static"

    @property
    def sqlalchemy_url(self) -> str:
        if self.database_url:
            return self.database_url
        user = quote_plus(self.db_user)
        password = quote_plus(self.db_password)
        return (
            f"mysql+aiomysql://{user}:{password}@{self.db_host}:{self.db_port}"
            f"/{self.db_name}?charset=utf8mb4"
        )

    @property
    def cors_origin_list(self) -> list[str]:
        raw = (self.cors_origins or "*").strip()
        if raw == "*":
            return ["*"]
        return [item.strip() for item in raw.split(",") if item.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
