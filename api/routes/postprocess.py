"""后处理 API 路由"""

from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from api.core.auth import get_current_api_key

router = APIRouter(prefix="/api/v1/postprocess", tags=["postprocess"])
router.api_dependencies.append(Depends(get_current_api_key))


class UpscaleRequest(BaseModel):
    input_path: str
    scale: int = Field(2, ge=2, le=4)
    model: str = "RealESRGAN_x4plus_anime_6B"
    output_dir: Optional[str] = None

class FaceRestoreRequest(BaseModel):
    input_path: str
    strength: float = Field(0.7, ge=0.0, le=1.0)
    model: str = "CodeFormer"
    output_dir: Optional[str] = None

class PipelineRequest(BaseModel):
    input_path: str
    steps: List[Dict]
    output_dir: Optional[str] = None


@router.post("/upscale")
async def upscale(req: UpscaleRequest):
    from api.services.postprocess_service import PostProcessService
    svc = PostProcessService()
    result = svc.upscale(req.input_path, scale=req.scale, model=req.model, output_dir=req.output_dir)
    if result.get("error"):
        raise HTTPException(400, result["error"])
    return result


@router.post("/face-restore")
async def face_restore(req: FaceRestoreRequest):
    from api.services.postprocess_service import PostProcessService
    svc = PostProcessService()
    result = svc.restore_face(req.input_path, strength=req.strength, model=req.model, output_dir=req.output_dir)
    if result.get("error"):
        raise HTTPException(400, result["error"])
    return result


@router.post("/pipeline")
async def run_pipeline(req: PipelineRequest):
    from api.services.postprocess_service import PostProcessService
    svc = PostProcessService()
    result = svc.run_pipeline(req.input_path, req.steps, output_dir=req.output_dir)
    return result


@router.get("/templates")
async def pipeline_templates():
    from api.services.postprocess_service import PostProcessService
    svc = PostProcessService()
    return {"templates": svc.get_pipeline_templates()}


@router.get("/models")
async def available_models():
    from api.services.postprocess_service import PostProcessService
    svc = PostProcessService()
    return svc.get_available_models()
