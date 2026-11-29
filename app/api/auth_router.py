"""登录用户信息。"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.auth import Principal, get_principal
from app.schemas import PrincipalOut

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.get("/me", response_model=PrincipalOut, summary="获取当前登录用户")
async def me(principal: Principal = Depends(get_principal)) -> PrincipalOut:
    return PrincipalOut(
        kind=principal.kind,
        id=principal.id,
        username=principal.username,
        nickname=principal.display_name,
        icon=principal.icon,
        roles=principal.roles,
        resources=principal.resources,
    )
