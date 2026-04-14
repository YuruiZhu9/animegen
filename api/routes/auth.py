"""API 认证路由"""

import hashlib
from fastapi import APIRouter, HTTPException

from api.core.config import get_config

router = APIRouter(prefix="/api/v1/auth", tags=["认证"])


@router.post("/token")
async def get_token(request: dict):
    """
    通过 API Key 获取访问令牌

    请求体: {"api_key": "your-api-key"}
    返回: {"token": "bearer-token", "expires_in": null}
    """
    api_key = request.get("api_key", "")

    if not api_key:
        raise HTTPException(400, "api_key 不能为空")

    cfg = get_config()

    if api_key not in cfg.api.api_keys:
        raise HTTPException(401, "无效的 API Key")

    token = hashlib.sha256(api_key.encode()).hexdigest()
    return {"token": token, "type": "bearer"}


@router.get("/status")
async def auth_status():
    """查询认证状态"""
    cfg = get_config()
    return {
        "auth_enabled": cfg.api.auth_enabled,
        "key_count": len(cfg.api.api_keys),
    }
