"""模型管理 API 路由"""

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from api.core.auth import get_current_api_key

router = APIRouter(prefix="/api/v1/models", tags=["models"])
router.api_dependencies.append(Depends(get_current_api_key))


class ModelInfo(BaseModel):
    name: str
    filename: str
    type: str
    path: str
    size_mb: float = 0.0

class SwitchRequest(BaseModel):
    model_name: str

class DownloadRequest(BaseModel):
    model_id: str
    url: Optional[str] = None

class StorageStats(BaseModel):
    illustrious_mb: float = 0
    lora_mb: float = 0
    controlnet_mb: float = 0
    upscale_mb: float = 0
    face_restore_mb: float = 0
    poly_mb: float = 0
    total_mb: float = 0


@router.get("/list")
async def list_models():
    from api.services.model_manager import ModelManager
    mgr = ModelManager()
    return mgr.scan_all()


@router.post("/switch")
async def switch_model(req: SwitchRequest):
    from api.services.sd_service import SDService
    svc = SDService()
    if not svc.is_healthy():
        raise HTTPException(503, "SD WebUI 服务不可用")
    success = svc.switch_model(req.model_name)
    if not success:
        raise HTTPException(400, f"切换模型失败: {req.model_name}")
    return {"status": "ok", "active_model": req.model_name}


@router.get("/lora")
async def list_loras():
    from api.services.model_manager import ModelManager
    mgr = ModelManager()
    return mgr.scan_loras()


@router.post("/download")
async def download_model(req: DownloadRequest):
    return {"status": "started", "model_id": req.model_id}


@router.get("/storage", response_model=StorageStats)
async def storage_stats():
    from api.services.model_manager import ModelManager
    mgr = ModelManager()
    stats = mgr.get_storage_stats()
    return StorageStats(
        illustrious_mb=stats.get("illustrious", 0),
        lora_mb=stats.get("lora", 0),
        controlnet_mb=stats.get("controlnet", 0),
        upscale_mb=stats.get("upscale", 0),
        face_restore_mb=stats.get("face_restore", 0),
        poly_mb=stats.get("poly", 0),
        total_mb=stats.get("total_mb", 0),
    )


@router.get("/find/{name}")
async def find_model(name: str):
    from api.services.model_manager import ModelManager
    mgr = ModelManager()
    results = mgr.find_by_name(name)
    return {"results": results, "count": len(results)}
