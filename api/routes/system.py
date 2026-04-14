"""系统状态 API 路由"""

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(prefix="/api/v1/system", tags=["system"])


class SystemStatus(BaseModel):
    sd_available: bool = False
    llm_available: bool = False
    api_version: str = "1.1.0"
    vram_total_mb: float = 0
    vram_used_mb: float = 0
    vram_free_mb: float = 0
    models_loaded: int = 0

class VRAMInfo(BaseModel):
    total_mb: float = 0
    used_mb: float = 0
    free_mb: float = 0
    usage_percent: float = 0.0
    temperature: int = 0

class ModeRequest(BaseModel):
    mode: str  # high_performance / low_vram / postprocess


@router.get("/status", response_model=SystemStatus)
async def system_status():
    sd_ok = False
    llm_ok = False
    try:
        from api.services.sd_service import SDService
        sd_ok = SDService().is_healthy()
    except Exception:
        pass
    try:
        from api.services.llm_service import LLMService
        llm_ok = LLMService().is_healthy()
    except Exception:
        pass
    return SystemStatus(sd_available=sd_ok, llm_available=llm_ok)


@router.get("/vram", response_model=VRAMInfo)
async def vram_info():
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        return VRAMInfo(
            total_mb=mem.total / (1024*1024),
            used_mb=mem.used / (1024*1024),
            free_mb=mem.free / (1024*1024),
            usage_percent=(mem.used / mem.total) * 100,
            temperature=temp,
        )
    except Exception:
        return VRAMInfo()


@router.post("/mode")
async def set_mode(req: ModeRequest):
    valid = {"high_performance", "low_vram", "postprocess"}
    if req.mode not in valid:
        return {"status": "error", "message": f"无效模式，可选: {valid}"}
    return {"status": "ok", "mode": req.mode}


@router.get("/logs")
async def get_logs(limit: int = 50):
    return {"logs": [], "count": 0}


@router.get("/health")
async def health_check():
    return {"status": "ok", "version": "1.1.0"}
