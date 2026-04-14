"""进程内缓存服务"""

import hashlib
import json
import logging
from functools import wraps
from typing import Any, Callable, Optional

from cachetools import TTLCache

logger = logging.getLogger(__name__)

# 全局缓存实例
_cache: dict[str, TTLCache] = {}


def _get_cache(name: str, maxsize: int = 128, ttl: int = 300) -> TTLCache:
    """获取或创建命名缓存"""
    if name not in _cache:
        _cache[name] = TTLCache(maxsize=maxsize, ttl=ttl)
    return _cache[name]


def _make_key(*args, **kwargs) -> str:
    """根据参数生成缓存 key"""
    key_data = {
        "args": args,
        "kwargs": {k: v for k, v in sorted(kwargs.items()) if v is not None},
    }
    key_str = json.dumps(key_data, sort_keys=True, default=str)
    return hashlib.md5(key_str.encode()).hexdigest()


def cached(
    name: str = "default",
    maxsize: int = 128,
    ttl: int = 300,
    key_fn: Optional[Callable[..., str]] = None,
):
    """
    缓存装饰器

    Args:
        name: 缓存名称（不同名称独立缓存）
        maxsize: 最大缓存条目数
        ttl: 过期时间（秒）
        key_fn: 自定义 key 生成函数，默认用参数哈希
    """
    def decorator(func: Callable) -> Callable:
        cache = _get_cache(name, maxsize, ttl)

        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            cache_key = key_fn(*args, **kwargs) if key_fn else _make_key(*args, **kwargs)

            if cache_key in cache:
                logger.debug(f"[cache hit] {func.__name__} key={cache_key[:8]}")
                return cache[cache_key]

            result = func(*args, **kwargs)
            cache[cache_key] = result
            logger.debug(f"[cache miss] {func.__name__} key={cache_key[:8]}")
            return result

        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            cache_key = key_fn(*args, **kwargs) if key_fn else _make_key(*args, **kwargs)

            if cache_key in cache:
                logger.debug(f"[cache hit] {func.__name__} key={cache_key[:8]}")
                return cache[cache_key]

            result = await func(*args, **kwargs)
            cache[cache_key] = result
            logger.debug(f"[cache miss] {func.__name__} key={cache_key[:8]}")
            return result

        # 根据函数是否为异步选择包装器
        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


def invalidate(name: str, key: Optional[str] = None):
    """
    清除缓存

    Args:
        name: 缓存名称
        key: 要清除的 key，不传则清除整个缓存
    """
    if name not in _cache:
        return

    if key is None:
        _cache[name].clear()
        logger.debug(f"[cache cleared] {name}")
    elif key in _cache[name]:
        del _cache[name][key]
        logger.debug(f"[cache invalidated] {name} key={key[:8]}")


def get_cache_info(name: str) -> dict:
    """获取缓存统计信息"""
    if name not in _cache:
        return {"exists": False}
    c = _cache[name]
    return {
        "exists": True,
        "size": len(c),
        "maxsize": c.maxsize,
        "ttl": c.ttl,
    }
