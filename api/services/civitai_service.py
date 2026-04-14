#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Civitai API 服务封装
提供模型搜索、下载、信息获取等功能
"""

import httpx
from typing import Optional, List, Dict, Any
from pathlib import Path
from pydantic import BaseModel, Field
import asyncio
from datetime import datetime


# ============================================================================
# Civitai API 基础配置
# ============================================================================

CIVITAI_API_BASE = "https://civitai.com/api/v1"
CIVITAI_BASE_URL = "https://civitai.com"


# ============================================================================
# Pydantic 模型定义
# ============================================================================

class ModelType(str):
    """模型类型枚举"""
    CHECKPOINT = "Checkpoint"
    LORA = "LoRA"
    CONTROLNET = "ControlNet"
    TEXTUAL_INVERSION = "TextualInversion"
    HYPERNETWORK = "Hypernetwork"
    AESTHETIC_GRADIENT = "AestheticGradient"
    LORAModel = "LORA"
    CONTROL_NET = "ControlNet"


class BaseModelType(str):
    """基础模型类型"""
    SD_1_5 = "SD 1.5"
    SD_2_0 = "SD 2.0"
    SD_2_1 = "SD 2.1"
    SDXL_1_0 = "SDXL 1.0"
    FLUX = "Flux"


class ModelImage(BaseModel):
    """模型图片信息"""
    url: str = Field(..., description="图片 URL")
    nsfw: str = Field(default="None", description="NSFW 级别")
    width: int = Field(default=512, description="图片宽度")
    height: int = Field(default=512, description="图片高度")
    hash: Optional[str] = Field(None, description="图片哈希")


class ModelVersion(BaseModel):
    """模型版本信息"""
    id: int = Field(..., description="版本 ID")
    model_id: int = Field(..., description="模型 ID")
    name: str = Field(..., description="版本名称")
    created_at: str = Field(..., description="创建时间")
    base_model: str = Field(..., description="基础模型类型")
    base_model_type: Optional[str] = Field(None, description="基础模型子类型")

    # 文件信息
    download_url: Optional[str] = Field(None, description="下载 URL")
    files: List[Dict[str, Any]] = Field(default_factory=list, description="文件列表")

    # 图片
    images: List[ModelImage] = Field(default_factory=list, description="示例图片")

    # 参数
    steps: Optional[int] = Field(None, description="采样步数")
    sampler: Optional[str] = Field(None, description="采样器")
    cfg_scale: Optional[float] = Field(None, description="CFG Scale")


class ModelInfo(BaseModel):
    """模型信息"""
    id: int = Field(..., description="模型 ID")
    name: str = Field(..., description="模型名称")
    description: Optional[str] = Field(None, description="模型描述")
    type: str = Field(..., description="模型类型")
    creator: Optional[str] = Field(None, description="创作者")
    creator_username: Optional[str] = Field(None, description="创作者用户名")

    # 统计
    download_count: int = Field(default=0, description="下载次数")
    favorite_count: int = Field(default=0, description="收藏次数")
    rating: Optional[float] = Field(None, description="评分")
    rating_count: int = Field(default=0, description="评分人数")

    # 标签
    tags: List[str] = Field(default_factory=list, description="标签")

    # 版本
    model_versions: List[ModelVersion] = Field(default_factory=list, description="版本列表")


class SearchRequest(BaseModel):
    """搜索请求"""
    query: str = Field(default="", description="搜索关键词")
    types: Optional[List[str]] = Field(None, description="模型类型过滤")
    base_models: Optional[List[str]] = Field(None, description="基础模型过滤")
    sort: str = Field(default="highest_rating", description="排序方式")
    period: str = Field(default="all_time", description="时间周期")
    limit: int = Field(default=20, ge=1, le=100, description="返回数量")
    page: int = Field(default=1, ge=1, description="页码")
    nsfw: str = Field(default="false", description="NSFW 过滤")


class SearchResponse(BaseModel):
    """搜索响应"""
    success: bool = Field(..., description="是否成功")
    models: List[ModelInfo] = Field(default_factory=list, description="模型列表")
    total: int = Field(default=0, description="总数")
    page: int = Field(default=1, description="当前页")


class DownloadRequest(BaseModel):
    """下载请求"""
    model_id: int = Field(..., description="模型 ID")
    version_id: Optional[int] = Field(None, description="版本 ID（默认最新）")
    save_path: str = Field(..., description="保存路径")
    file_index: int = Field(default=0, description="文件索引（多文件时）")


class DownloadProgress(BaseModel):
    """下载进度"""
    model_id: int = Field(..., description="模型 ID")
    file_name: str = Field(..., description="文件名")
    downloaded: int = Field(default=0, description="已下载字节")
    total: int = Field(default=0, description="总字节数")
    percentage: float = Field(default=0.0, description="进度百分比")
    speed: float = Field(default=0.0, description="下载速度（字节/秒）")
    status: str = Field(default="pending", description="状态：pending/downloading/completed/failed")


# ============================================================================
# Civitai 服务类
# ============================================================================

class CivitaiService:
    """
    Civitai API 服务封装

    提供:
    - search_models(): 搜索模型
    - get_model_info(): 获取模型详情
    - get_model_versions(): 获取模型版本
    - download_model(): 下载模型
    - get_download_url(): 获取下载链接
    """

    def __init__(self, api_key: Optional[str] = None):
        """
        初始化 Civitai 服务

        Args:
            api_key: Civitai API 密钥（可选）
        """
        self.api_key = api_key
        self.base_url = CIVITAI_API_BASE

        # HTTP 客户端配置
        self.headers = {
            "User-Agent": "animegen-v1/1.0",
            "Accept": "application/json",
        }
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"

        # 同步客户端
        self.client = httpx.Client(
            headers=self.headers,
            timeout=httpx.Timeout(30.0, connect=10.0),
            follow_redirects=True,
        )

        # 异步客户端（延迟初始化）
        self._async_client = None

    @property
    def async_client(self) -> httpx.AsyncClient:
        """获取异步 HTTP 客户端"""
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(
                headers=self.headers,
                timeout=httpx.Timeout(30.0, connect=10.0),
                follow_redirects=True,
            )
        return self._async_client

    def _get(self, endpoint: str, params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """
        GET 请求

        Args:
            endpoint: API 端点
            params: 查询参数

        Returns:
            响应数据字典，失败返回 None
        """
        url = f"{self.base_url}/{endpoint}"

        try:
            response = self.client.get(url, params=params)
            response.raise_for_status()
            return response.json()

        except httpx.HTTPStatusError as e:
            print(f"[CivitaiService] HTTP 错误: {e.response.status_code}")
            return None
        except httpx.RequestError as e:
            print(f"[CivitaiService] 请求错误: {e}")
            return None
        except Exception as e:
            print(f"[CivitaiService] 未知错误: {e}")
            return None

    # ========================================================================
    # 模型搜索
    # ========================================================================

    def search_models(self, request: SearchRequest) -> SearchResponse:
        """
        搜索模型

        Args:
            request: 搜索请求

        Returns:
            SearchResponse: 搜索结果
        """
        params = {
            "query": request.query,
            "sort": request.sort,
            "period": request.period,
            "limit": request.limit,
            "page": request.page,
            "nsfw": request.nsfw,
        }

        # 添加类型过滤
        if request.types:
            params["types"] = ",".join(request.types)

        # 添加基础模型过滤
        if request.base_models:
            params["baseModels"] = ",".join(request.base_models)

        result = self._get("models", params)

        if result is None:
            return SearchResponse(
                success=False,
                models=[],
                total=0,
                page=request.page,
            )

        # 解析结果
        items = result.get("items", [])
        metadata = result.get("metadata", {})

        models = []
        for item in items:
            try:
                # 解析模型版本
                versions = []
                for v in item.get("modelVersions", []):
                    images = [
                        ModelImage(
                            url=img.get("url", ""),
                            nsfw=img.get("nsfw", "None"),
                            width=img.get("width", 512),
                            height=img.get("height", 512),
                        )
                        for img in v.get("images", [])
                    ]

                    versions.append(ModelVersion(
                        id=v.get("id", 0),
                        model_id=v.get("modelId", 0),
                        name=v.get("name", ""),
                        created_at=v.get("createdAt", ""),
                        base_model=v.get("baseModel", ""),
                        base_model_type=v.get("baseModelType"),
                        files=v.get("files", []),
                        images=images,
                    ))

                model = ModelInfo(
                    id=item.get("id", 0),
                    name=item.get("name", ""),
                    description=item.get("description"),
                    type=item.get("type", ""),
                    creator=item.get("creator", {}).get("username"),
                    tags=item.get("tags", []),
                    model_versions=versions,
                )

                models.append(model)

            except Exception as e:
                print(f"[CivitaiService] 解析模型失败: {e}")
                continue

        return SearchResponse(
            success=True,
            models=models,
            total=metadata.get("totalPages", 0) * request.limit,
            page=request.page,
        )

    # ========================================================================
    # 模型信息获取
    # ========================================================================

    def get_model_info(self, model_id: int) -> Optional[ModelInfo]:
        """
        获取模型详情

        Args:
            model_id: 模型 ID

        Returns:
            ModelInfo: 模型信息，失败返回 None
        """
        result = self._get(f"models/{model_id}")

        if result is None:
            return None

        try:
            # 解析模型版本
            versions = []
            for v in result.get("modelVersions", []):
                images = [
                    ModelImage(
                        url=img.get("url", ""),
                        nsfw=img.get("nsfw", "None"),
                        width=img.get("width", 512),
                        height=img.get("height", 512),
                    )
                    for img in v.get("images", [])
                ]

                versions.append(ModelVersion(
                    id=v.get("id", 0),
                    model_id=v.get("modelId", 0),
                    name=v.get("name", ""),
                    created_at=v.get("createdAt", ""),
                    base_model=v.get("baseModel", ""),
                    base_model_type=v.get("baseModelType"),
                    files=v.get("files", []),
                    images=images,
                ))

            return ModelInfo(
                id=result.get("id", 0),
                name=result.get("name", ""),
                description=result.get("description"),
                type=result.get("type", ""),
                creator=result.get("creator", {}).get("username"),
                tags=result.get("tags", []),
                model_versions=versions,
            )

        except Exception as e:
            print(f"[CivitaiService] 解析模型详情失败: {e}")
            return None

    def get_model_versions(self, model_id: int) -> List[ModelVersion]:
        """
        获取模型的所有版本

        Args:
            model_id: 模型 ID

        Returns:
            List[ModelVersion]: 版本列表
        """
        info = self.get_model_info(model_id)
        return info.model_versions if info else []

    def get_version_info(self, model_id: int, version_id: int) -> Optional[ModelVersion]:
        """
        获取指定版本信息

        Args:
            model_id: 模型 ID
            version_id: 版本 ID

        Returns:
            ModelVersion: 版本信息，失败返回 None
        """
        result = self._get(f"models/{model_id}/version/{version_id}")

        if result is None:
            return None

        try:
            images = [
                ModelImage(
                    url=img.get("url", ""),
                    nsfw=img.get("nsfw", "None"),
                    width=img.get("width", 512),
                    height=img.get("height", 512),
                )
                for img in result.get("images", [])
            ]

            return ModelVersion(
                id=result.get("id", 0),
                model_id=result.get("modelId", 0),
                name=result.get("name", ""),
                created_at=result.get("createdAt", ""),
                base_model=result.get("baseModel", ""),
                base_model_type=result.get("baseModelType"),
                files=result.get("files", []),
                images=images,
            )

        except Exception as e:
            print(f"[CivitaiService] 解析版本信息失败: {e}")
            return None

    # ========================================================================
    # 下载功能
    # ========================================================================

    def get_download_url(self, model_id: int, version_id: Optional[int] = None, file_index: int = 0) -> Optional[str]:
        """
        获取模型下载链接

        Args:
            model_id: 模型 ID
            version_id: 版本 ID（None 表示最新版本）
            file_index: 文件索引（多文件时）

        Returns:
            str: 下载 URL，失败返回 None
        """
        if version_id is None:
            # 获取最新版本
            versions = self.get_model_versions(model_id)
            if not versions:
                return None
            version_id = versions[0].id

        result = self._get(f"models/{model_id}/version/{version_id}")

        if result is None:
            return None

        try:
            files = result.get("files", [])
            if not files:
                return None

            file_index = min(file_index, len(files) - 1)
            download_url = files[file_index].get("downloadUrl")

            if download_url:
                # 完整 URL
                if download_url.startswith("http"):
                    return download_url
                return f"{CIVITAI_BASE_URL}{download_url}"

        except Exception as e:
            print(f"[CivitaiService] 获取下载链接失败: {e}")

        return None

    def download_model(
        self,
        model_id: int,
        save_path: str,
        version_id: Optional[int] = None,
        file_index: int = 0,
        progress_callback: Optional[callable] = None,
    ) -> bool:
        """
        下载模型文件

        Args:
            model_id: 模型 ID
            save_path: 保存路径
            version_id: 版本 ID（None 表示最新版本）
            file_index: 文件索引
            progress_callback: 进度回调函数

        Returns:
            bool: 是否下载成功
        """
        # 获取下载链接
        download_url = self.get_download_url(model_id, version_id, file_index)
        if not download_url:
            print(f"[CivitaiService] 无法获取下载链接")
            return False

        # 获取文件名
        if version_id is None:
            versions = self.get_model_versions(model_id)
            if versions:
                version_id = versions[0].id

        version_info = self.get_version_info(model_id, version_id)
        if version_info and version_info.files:
            file_index = min(file_index, len(version_info.files) - 1)
            file_name = version_info.files[file_index].get("name", f"model_{model_id}.safetensors")
        else:
            file_name = f"model_{model_id}.safetensors"

        # 保存路径
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        file_path = save_path / file_name

        # 下载文件
        try:
            with self.client.stream("GET", download_url) as response:
                response.raise_for_status()

                total_size = int(response.headers.get("content-length", 0))
                downloaded = 0

                with open(file_path, "wb") as f:
                    for chunk in response.iter_bytes(chunk_size=8192):
                        f.write(chunk)
                        downloaded += len(chunk)

                        if progress_callback and total_size > 0:
                            progress_callback(
                                model_id=model_id,
                                file_name=file_name,
                                downloaded=downloaded,
                                total=total_size,
                            )

            print(f"[CivitaiService] 下载完成: {file_path}")
            return True

        except Exception as e:
            print(f"[CivitaiService] 下载失败: {e}")
            return False

    # ========================================================================
    # 异步方法
    # ========================================================================

    async def search_models_async(self, request: SearchRequest) -> SearchResponse:
        """异步搜索模型"""
        # TODO: 实现异步版本
        return self.search_models(request)

    async def download_model_async(
        self,
        model_id: int,
        save_path: str,
        version_id: Optional[int] = None,
        file_index: int = 0,
        progress_callback: Optional[callable] = None,
    ) -> bool:
        """异步下载模型"""
        # TODO: 实现异步版本
        return self.download_model(model_id, save_path, version_id, file_index, progress_callback)

    # ========================================================================
    # 工具方法
    # ========================================================================

    def close(self):
        """关闭 HTTP 客户端"""
        self.client.close()
        if self._async_client:
            import asyncio
            asyncio.create_task(self._async_client.aclose())

    def __enter__(self):
        """上下文管理器入口"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器退出"""
        self.close()


# ============================================================================
# 单例实例
# ============================================================================

_service_instance: Optional[CivitaiService] = None


def get_civitai_service(api_key: Optional[str] = None) -> CivitaiService:
    """
    获取 Civitai 服务单例实例

    Args:
        api_key: API 密钥（可选）

    Returns:
        CivitaiService: 服务实例
    """
    global _service_instance
    if _service_instance is None:
        _service_instance = CivitaiService(api_key=api_key)
    return _service_instance


# ============================================================================
# 模块导出
# ============================================================================

__all__ = [
    # 枚举
    "ModelType",
    "BaseModelType",
    # Pydantic 模型
    "ModelImage",
    "ModelVersion",
    "ModelInfo",
    "SearchRequest",
    "SearchResponse",
    "DownloadRequest",
    "DownloadProgress",
    # Service 类
    "CivitaiService",
    "get_civitai_service",
]
