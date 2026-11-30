"""图片存储：优先阿里云 OSS，未配置时回退到本地静态目录。

使用 OSS 的 V1 签名直接发起 HTTP PUT，避免引入额外 SDK 依赖；
上传对象设置为 public-read，便于小程序与工作台直接展示图片。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import mimetypes
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

EXT_BY_TYPE = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
}


def _oss_sign(
    secret: str,
    method: str,
    content_type: str,
    date: str,
    oss_headers: str,
    bucket: str,
    key: str,
) -> str:
    string_to_sign = (
        f"{method}\n\n{content_type}\n{date}\n{oss_headers}/{bucket}/{key}"
    )
    digest = hmac.new(
        secret.encode("utf-8"), string_to_sign.encode("utf-8"), hashlib.sha1
    ).digest()
    return base64.b64encode(digest).decode("utf-8")


def _build_key(settings: Settings, content_type: str) -> str:
    now = datetime.now()
    ext = EXT_BY_TYPE.get(content_type) or mimetypes.guess_extension(content_type) or ".jpg"
    prefix = settings.oss_dir_prefix.strip("/")
    return f"{prefix}/{now:%Y/%m}/{uuid.uuid4().hex}{ext}"


async def _put_oss(settings: Settings, key: str, data: bytes, content_type: str) -> str:
    date = datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")
    oss_headers = "x-oss-object-acl:public-read\n"
    signature = _oss_sign(
        settings.aliyun_key_secret,
        "PUT",
        content_type,
        date,
        oss_headers,
        settings.oss_bucket,
        key,
    )
    endpoint = settings.oss_endpoint.replace("https://", "").replace("http://", "")
    url = f"https://{settings.oss_bucket}.{endpoint}/{key}"
    headers = {
        "Content-Type": content_type,
        "Date": date,
        "x-oss-object-acl": "public-read",
        "Authorization": f"OSS {settings.aliyun_key_id}:{signature}",
    }
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.put(url, content=data, headers=headers)
    if response.status_code >= 400:
        raise RuntimeError(
            f"OSS 上传失败 HTTP {response.status_code}: {response.text[:200]}"
        )
    return url


def _save_local(settings: Settings, key: str, data: bytes) -> str:
    target = Path(settings.upload_local_dir) / key
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return key


async def save_image(
    settings: Settings,
    data: bytes,
    content_type: str,
    *,
    public_base_url: str,
) -> dict[str, Any]:
    """保存图片并返回 {url, key, size, content_type}。"""
    content_type = (content_type or "").split(";")[0].strip().lower()
    if content_type == "image/jpg":
        content_type = "image/jpeg"
    key = _build_key(settings, content_type)

    if settings.oss_enabled:
        try:
            url = await _put_oss(settings, key, data, content_type)
            return {
                "url": url,
                "key": key,
                "size": len(data),
                "content_type": content_type,
                "storage": "oss",
            }
        except Exception as exc:  # noqa: BLE001 - OSS 故障时回退本地，避免上传链路中断
            logger.warning("OSS 上传失败，回退本地存储: %s", exc)

    local_key = _save_local(settings, key, data)
    base = public_base_url.rstrip("/")
    return {
        "url": f"{base}/uploads/{local_key}",
        "key": local_key,
        "size": len(data),
        "content_type": content_type,
        "storage": "local",
    }


def is_managed_url(settings: Settings, url: str) -> bool:
    """仅允许本服务产生的图片地址，避免消息里写入外链。"""
    if not url:
        return False
    parsed = urlparse(url)
    if not parsed.scheme or not parsed.netloc:
        return False
    if settings.oss_enabled and url.startswith(settings.oss_base_url.rstrip("/") + "/"):
        return True
    return "/uploads/" in parsed.path


def key_from_url(settings: Settings, url: str) -> str | None:
    parsed = urlparse(url)
    if settings.oss_enabled and url.startswith(settings.oss_base_url.rstrip("/") + "/"):
        return parsed.path.lstrip("/")
    marker = "/uploads/"
    if marker in parsed.path:
        return parsed.path.split(marker, 1)[1]
    return None


def local_path(settings: Settings, url: str) -> Path | None:
    key = key_from_url(settings, url)
    if not key:
        return None
    path = Path(settings.upload_local_dir) / key
    return path if path.exists() else None
