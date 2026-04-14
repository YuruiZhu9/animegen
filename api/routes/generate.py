"""生成相关 API 路由"""

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from api.core.auth import get_current_api_key

router = APIRouter(prefix="/api/v1/generate", tags=["generate"])
router.api_dependencies.append(Depends(get_current_api_key))


# ─── 请求/响应模型 ───

class LoraRef(BaseModel):
    name: str
    weight: float = 1.0

class Txt2ImgRequest(BaseModel):
    prompt: str
    negative_prompt: str = ""
    seed: int = -1
    steps: int = 25
    cfg_scale: float = 7.0
    sampler_name: str = "DPM++ 2M Karras"
    width: int = 1024
    height: int = 1024
    loras: List[LoraRef] = []
    override_settings: dict = {}

class Img2ImgRequest(BaseModel):
    init_images: List[str]
    prompt: str = ""
    negative_prompt: str = ""
    seed: int = -1
    steps: int = 25
    cfg_scale: float = 7.0
    sampler_name: str = "DPM++ 2M Karras"
    denoising_strength: float = 0.5
    width: int = 1024
    height: int = 1024
    loras: List[LoraRef] = []

class InpaintRequest(BaseModel):
    init_image: str
    mask: str
    prompt: str = ""
    negative_prompt: str = ""
    seed: int = -1
    steps: int = 25
    cfg_scale: float = 7.0
    sampler_name: str = "DPM++ 2M Karras"
    denoising_strength: float = 0.75
    inpaint_full_res: bool = True

class BatchRequest(BaseModel):
    prompts: List[str]
    negative_prompt: str = ""
    steps: int = 25
    cfg_scale: float = 7.0
    sampler_name: str = "DPM++ 2M Karras"
    width: int = 1024
    height: int = 1024
    seeds: Optional[List[int]] = None
    loras: List[LoraRef] = []

class GenerateResponse(BaseModel):
    images: List[str] = []
    seed: int = -1
    parameters: dict = {}
    generation_time_ms: Optional[int] = None

class ProgressResponse(BaseModel):
    progress: float = 0.0
    eta_relative: float = 0.0
    state: dict = {}


# ─── 路由 ───

@router.post("/txt2img", response_model=GenerateResponse)
async def txt2img(req: Txt2ImgRequest):
    from api.services.sd_service import SDService
    svc = SDService()
    if not svc.is_healthy():
        raise HTTPException(503, "SD WebUI 服务不可用")
    loras = [l.model_dump() for l in req.loras] if req.loras else None
    result = svc.txt2img(
        prompt=req.prompt, negative_prompt=req.negative_prompt,
        seed=req.seed, steps=req.steps, cfg_scale=req.cfg_scale,
        sampler_name=req.sampler_name, width=req.width, height=req.height,
        loras=loras, override_settings=req.override_settings,
    )
    return GenerateResponse(**result)


@router.post("/img2img", response_model=GenerateResponse)
async def img2img(req: Img2ImgRequest):
    from api.services.sd_service import SDService
    svc = SDService()
    if not svc.is_healthy():
        raise HTTPException(503, "SD WebUI 服务不可用")
    loras = [l.model_dump() for l in req.loras] if req.loras else None
    result = svc.img2img(
        init_images=req.init_images, prompt=req.prompt,
        negative_prompt=req.negative_prompt, seed=req.seed,
        steps=req.steps, cfg_scale=req.cfg_scale,
        sampler_name=req.sampler_name, denoising_strength=req.denoising_strength,
        width=req.width, height=req.height, loras=loras,
    )
    return GenerateResponse(**result)


@router.post("/inpaint", response_model=GenerateResponse)
async def inpaint(req: InpaintRequest):
    from api.services.sd_service import SDService
    svc = SDService()
    if not svc.is_healthy():
        raise HTTPException(503, "SD WebUI 服务不可用")
    result = svc.inpaint(
        init_image=req.init_image, mask=req.mask, prompt=req.prompt,
        negative_prompt=req.negative_prompt, seed=req.seed,
        steps=req.steps, cfg_scale=req.cfg_scale,
        sampler_name=req.sampler_name, denoising_strength=req.denoising_strength,
        inpaint_full_res=req.inpaint_full_res,
    )
    return GenerateResponse(**result)


@router.get("/progress", response_model=ProgressResponse)
async def get_progress():
    from api.services.sd_service import SDService
    svc = SDService()
    if not svc.is_healthy():
        return ProgressResponse()
    data = svc.get_progress()
    return ProgressResponse(
        progress=data.get("progress", 0.0),
        eta_relative=data.get("eta_relative", 0.0),
        state=data.get("state", {}),
    )


@router.post("/interrogate")
async def interrogate(image: str, model: str = "clip"):
    """图片→提示词反推 (CLIP / DeepDanbooru)"""
    from api.services.sd_service import SDService
    svc = SDService()
    if not svc.is_healthy():
        raise HTTPException(503, "SD WebUI 服务不可用")
    result = svc.interrogate(image, model=model)
    return {"caption": result.get("caption", ""), "model": model}


@router.post("/batch")
async def batch_generate(req: BatchRequest):
    from api.services.sd_service import SDService
    svc = SDService()
    if not svc.is_healthy():
        raise HTTPException(503, "SD WebUI 服务不可用")
    results = []
    for i, prompt in enumerate(req.prompts):
        seed = req.seeds[i] if req.seeds and i < len(req.seeds) else -1
        loras = [l.model_dump() for l in req.loras] if req.loras else None
        result = svc.txt2img(
            prompt=prompt, negative_prompt=req.negative_prompt,
            seed=seed, steps=req.steps, cfg_scale=req.cfg_scale,
            sampler_name=req.sampler_name, width=req.width, height=req.height,
            loras=loras,
        )
        results.append(result)
    return {"results": results, "total": len(results)}
