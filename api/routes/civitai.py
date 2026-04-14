#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Civitai API 路由
提供模型搜索、下载、信息获取等 API 接口
"""

from typing import Optional, List
from fastapi import APIRouter, Depends, Query, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field

from api.core.auth import get_current_api_key

# 导入 Civitai 服务
from api.services.civitai_service import (
    CivitaiService,
    get_civitai_service,
    SearchRequest,
    SearchResponse,
    ModelInfo,
    ModelVersion,
)


# ============================================================================
# 请求/响应模型
# ============================================================================

class SearchModelsRequest(BaseModel):
    """搜索模型请求"""
    query: str = Field(default="", description="搜索关键词")
    types: Optional[List[str]] = Field(None, description="模型类型过滤")
    base_models: Optional[List[str]] = Field(None, description="基础模型过滤")
    sort: str = Field(default="highest_rating", description="排序方式")
    period: str = Field(default="all_time", description="时间周期")
    limit: int = Field(default=20, ge=1, le=100, description="返回数量")
    page: int = Field(default=1, ge=1, description="页码")
    nsfw: str = Field(default="false", description="NSFW 过滤")


class DownloadModelRequest(BaseModel):
    """下载模型请求"""
    model_id: int = Field(..., description="模型 ID")
    version_id: Optional[int] = Field(None, description="版本 ID（默认最新）")
    save_path: str = Field(..., description="保存路径")
    file_index: int = Field(default=0, description="文件索引")


class DownloadStatusResponse(BaseModel):
    """下载状态响应"""
    success: bool = Field(..., description="是否成功")
    model_id: int = Field(..., description="模型 ID")
    status: str = Field(..., description="下载状态")
    downloaded: int = Field(default=0, description="已下载字节")
    total: int = Field(default=0, description="总字节数")
    percentage: float = Field(default=0.0, description="进度百分比")
    preview_url: str = Field(default="", description="模型预览图 URL")


# ============================================================================
# 全局变量（下载管理）
# ============================================================================

_download_tasks: dict = {}


# ============================================================================
# 路由定义
# ============================================================================

router = APIRouter(
    prefix="/api/civitai",
    tags=["Civitai"],
)
router.api_dependencies.append(Depends(get_current_api_key))


# ============================================================================
# 端点实现
# ============================================================================

@router.post("/search", response_model=SearchResponse, summary="搜索模型")
async def search_models(request: SearchModelsRequest):
    """
    搜索 Civitai 模型

    - **query**: 搜索关键词
    - **types**: 模型类型过滤
    - **base_models**: 基础模型过滤
    - **sort**: 排序方式（highest_rating, most_downloaded, newest）
    - **period**: 时间周期
    - **limit**: 返回数量（1-100）
    - **page**: 页码
    - **nsfw**: NSFW 过滤
    """
    service = get_civitai_service()

    search_request = SearchRequest(
        query=request.query,
        types=request.types,
        base_models=request.base_models,
        sort=request.sort,
        period=request.period,
        limit=request.limit,
        page=request.page,
        nsfw=request.nsfw,
    )

    result = service.search_models(search_request)
    return result


@router.get("/models/{model_id}", response_model=Optional[ModelInfo], summary="获取模型详情")
async def get_model_info(model_id: int):
    """
    获取指定模型的详细信息

    - **model_id**: 模型 ID
    """
    service = get_civitai_service()
    return service.get_model_info(model_id)


@router.get("/models/{model_id}/versions", response_model=List[ModelVersion], summary="获取模型版本")
async def get_model_versions(model_id: int):
    """
    获取指定模型的所有版本

    - **model_id**: 模型 ID
    """
    service = get_civitai_service()
    return service.get_model_versions(model_id)


@router.get("/models/{model_id}/versions/{version_id}", response_model=Optional[ModelVersion], summary="获取版本详情")
async def get_version_info(model_id: int, version_id: int):
    """
    获取指定版本的详细信息

    - **model_id**: 模型 ID
    - **version_id**: 版本 ID
    """
    service = get_civitai_service()
    return service.get_version_info(model_id, version_id)


@router.post("/download", summary="下载模型")
async def download_model(request: DownloadModelRequest, background_tasks: BackgroundTasks):
    """
    下载指定模型到本地

    - **model_id**: 模型 ID
    - **version_id**: 版本 ID（可选，默认最新版本）
    - **save_path**: 保存路径
    - **file_index**: 文件索引（多文件时）

    下载在后台异步执行，返回下载任务 ID
    """
    import threading
    import uuid
    from pathlib import Path

    task_id = f"civitai_{request.model_id}_{uuid.uuid4().hex[:8]}"
    save_path = Path(request.save_path)

    # 初始化任务状态
    _download_tasks[task_id] = {
        "model_id": request.model_id,
        "status": "starting",
        "downloaded": 0,
        "total": 0,
        "percentage": 0.0,
        "file_name": "",
        "preview_url": "",
    }

    def progress_callback(model_id: int, file_name: str, downloaded: int, total: int):
        _download_tasks[task_id].update({
            "status": "downloading",
            "downloaded": downloaded,
            "total": total,
            "percentage": (downloaded / total * 100) if total > 0 else 0,
            "file_name": file_name,
        })

    def do_download():
        svc = get_civitai_service()

        # 获取预览图 URL
        try:
            model_info = svc.get_model_info(request.model_id)
            if model_info and hasattr(model_info, "image_url"):
                _download_tasks[task_id]["preview_url"] = model_info.image_url
        except Exception:
            pass

        success = svc.download_model(
            model_id=request.model_id,
            save_path=str(save_path),
            version_id=request.version_id,
            file_index=request.file_index,
            progress_callback=progress_callback,
        )
        _download_tasks[task_id]["status"] = "completed" if success else "failed"

    background_tasks.add_task(do_download)

    return {
        "success": True,
        "task_id": task_id,
        "status": "started",
        "save_path": str(save_path),
    }


@router.get("/download/{task_id}", response_model=DownloadStatusResponse, summary="获取下载状态")
async def get_download_status(task_id: str):
    """
    获取下载任务的状态和进度

    - **task_id**: 下载任务 ID
    """
    task = _download_tasks.get(task_id)
    if not task:
        raise HTTPException(404, f"下载任务未找到: {task_id}")

    return DownloadStatusResponse(
        success=task["status"] == "completed",
        model_id=task["model_id"],
        status=task["status"],
        downloaded=task["downloaded"],
        total=task["total"],
        percentage=task["percentage"],
        preview_url=task.get("preview_url", ""),
    )


@router.delete("/download/{task_id}", summary="取消下载")
async def cancel_download(task_id: str):
    """
    取消正在进行的下载任务

    - **task_id**: 下载任务 ID
    """
    task = _download_tasks.get(task_id)
    if not task:
        raise HTTPException(404, f"下载任务未找到: {task_id}")

    if task["status"] in ("completed", "failed"):
        return {
            "success": False,
            "message": f"任务已 {task['status']}，无法取消",
        }

    task["status"] = "cancelled"
    return {
        "success": True,
        "message": "下载已取消",
        "task_id": task_id,
    }


@router.get("/types", summary="获取模型类型列表")
async def get_model_types():
    """
    获取所有支持的模型类型

    返回 Civitai 支持的模型类型列表
    """
    return {
        "success": True,
        "types": [
            "Checkpoint",
            "LoRA",
            "ControlNet",
            "TextualInversion",
            "Hypernetwork",
            "AestheticGradient",
            "LORA",
            "ControlNet",
        ],
    }


@router.get("/base-models", summary="获取基础模型列表")
async def get_base_models():
    """
    获取所有支持的基础模型

    返回 Civitai 支持的基础模型列表
    """
    return {
        "success": True,
        "base_models": [
            "SD 1.5",
            "SD 2.0",
            "SD 2.1",
            "SDXL 1.0",
            "Flux",
        ],
    }


@router.get("/sort-options", summary="获取排序选项")
async def get_sort_options():
    """
    获取所有可用的排序选项

    返回支持的排序方式列表
    """
    return {
        "success": True,
        "sort_options": [
            {"value": "highest_rating", "label": "最高评分"},
            {"value": "most_downloaded", "label": "最多下载"},
            {"value": "newest", "label": "最新上传"},
            {"value": "most_favorites", "label": "最多收藏"},
        ],
    }
