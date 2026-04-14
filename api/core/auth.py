"""API 认证依赖"""

from typing import Optional

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

from api.core.config import get_config

# Header 名称
bearer_scheme = APIKeyHeader(name="Authorization", auto_error=False)


def _generate_token(api_key: str) -> str:
    """
    用 API Key 生成 Bearer Token（简化版：直接返回 key 哈希）
    实际生产环境建议用 JWT，这里保持轻量
    """
    import hashlib
    return hashlib.sha256(api_key.encode()).hexdigest()


async def get_current_api_key(
    authorization: Optional[str] = Security(bearer_scheme),
) -> str:
    """
    认证依赖：验证 Bearer Token
    """
    cfg = get_config()

    if not cfg.api.auth_enabled:
        return "dev-mode"

    if authorization is None:
        raise HTTPException(
            status_code=401,
            detail={"error": {"code": "MISSING_AUTH", "message": "缺少 Authorization header"}},
        )

    # 支持 "Bearer <token>" 格式
    parts = authorization.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(
            status_code=401,
            detail={"error": {"code": "INVALID_AUTH_FORMAT", "message": "Authorization 格式应为: Bearer <token>"}},
        )

    token = parts[1]

    # 验证 token（通过 key 哈希反向验证）
    valid_tokens = {_generate_token(k) for k in cfg.api.api_keys}

    if token not in valid_tokens:
        raise HTTPException(
            status_code=401,
            detail={"error": {"code": "INVALID_TOKEN", "message": "无效的访问令牌"}},
        )

    return token


def verify_api_key(api_key: str) -> bool:
    """直接验证原始 API Key（用于内部/CLI 场景）"""
    cfg = get_config()
    if not cfg.api.auth_enabled:
        return True
    return api_key in cfg.api.api_keys


async def get_optional_api_key(
    authorization: Optional[str] = Security(bearer_scheme),
) -> Optional[str]:
    """
    可选认证：不传 header 也能通过（用于公开端点）
    """
    if authorization is None:
        return None
    try:
        return await get_current_api_key(authorization)
    except HTTPException:
        return None
