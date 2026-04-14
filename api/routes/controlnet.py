#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ControlNet API 路由
提供 ControlNet 模型管理、参数构建、生成的 API 接口
"""

from fastapi import APIRouter, Depends, Query, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any

from api.core.auth import get_current_api_key
from api.services.controlnet_service import (
    ControlNetService,
    ControlNetType,
    Preprocessor,
    ControlNetUnit,
    get_controlnet_service,
)


# ============================================================================
# 请求/响应模型
# ============================================================================

class ModelTypeInfo(BaseModel):
    """模型类型信息"""
    type: str = Field(..., description="类型标识")
    name: str = Field(..., description="显示名称")
    description: str = Field(..., description="描述")
    preprocessor: str = Field(..., description="默认预处理器")
    recommended_weight: float = Field(..., description="推荐权重")


class ListModelsResponse(BaseModel):
    """模型列表响应"""
    success: bool
    models: List[Dict[str, Any]]
    types: List[ModelTypeInfo]


class ProcessorsResponse(BaseModel):
    """预处理器列表响应"""
    success: bool
    processors: Dict[str, List[str]]


class BuildUnitRequest(BaseModel):
    """构建 ControlNet 单元请求"""
    input_image: str = Field(..., description="输入图像 (Base64)")
    model: str = Field(..., description="模型名称")
    cn_type: ControlNetType = Field(ControlNetType.CANNY, description="ControlNet 类型")
    weight: float = Field(1.0, ge=0.0, le=2.0, description="权重")
    processor_res: int = Field(512, ge=64, le=2048, description="预处理器分辨率")
    threshold_a: float = Field(64.0, description="阈值 A")
    threshold_b: float = Field(64.0, description="阈值 B")
    guidance_start: float = Field(0.0, ge=0.0, le=1.0, description="引导起始")
    guidance_end: float = Field(1.0, ge=0.0, le=1.0, description="引导结束")


class ControlNetGenerateRequest(BaseModel):
    """ControlNet 生成请求"""
    prompt: str = Field(..., min_length=1, description="正面提示词")
    negative_prompt: str = Field("", description="负面提示词")
    controlnet_units: List[ControlNetUnit] = Field(..., min_length=1, max_length=3, description="ControlNet 单元列表")

    # 生成参数
    width: int = Field(1024, ge=512, le=1536, description="图片宽度")
    height: int = Field(1024, ge=512, le=1536, description="图片高度")
    steps: int = Field(25, ge=10, le=150, description="采样步数")
    cfg_scale: float = Field(7.0, ge=1.0, le=30.0, description="CFG Scale")
    sampler_name: str = Field("DPM++ 2M Karras", description="采样器")
    seed: int = Field(-1, description="随机种子")
    batch_size: int = Field(1, ge=1, le=4, description="批次大小")


class PreprocessRequest(BaseModel):
    """预处理请求"""
    image: str = Field(..., description="输入图像 (Base64)")
    processor: str = Field(..., description="预处理器名称")
    processor_res: int = Field(512, ge=64, le=2048, description="处理器分辨率")
    threshold_a: float = Field(64.0, description="阈值 A")
    threshold_b: float = Field(64.0, description="阈值 B")


# ============================================================================
# 路由定义
# ============================================================================

router = APIRouter(
    prefix="/controlnet",
    tags=["controlnet"],
    responses={404: {"description": "Not found"}},
)
router.api_dependencies.append(Depends(get_current_api_key))

# 服务实例
_cn_service: Optional[ControlNetService] = None


def get_cn_service() -> ControlNetService:
    """获取 ControlNet 服务实例"""
    global _cn_service
    if _cn_service is None:
        _cn_service = get_controlnet_service()
    return _cn_service


# ============================================================================
# 端点实现（骨架）
# ============================================================================

@router.get("/types", response_model=List[ModelTypeInfo])
async def list_types():
    """
    获取 ControlNet 类型列表

    返回所有支持的 ControlNet 类型和说明。

    @todo: 返回实际的类型信息
    """
    service = get_cn_service()

    types = []
    for cn_type in ControlNetType:
        info = service.get_model_info(cn_type)
        types.append(ModelTypeInfo(
            type=cn_type.value,
            name=info.get("name", cn_type.value),
            description=info.get("description", ""),
            preprocessor=info.get("preprocessor", ""),
            recommended_weight=info.get("recommended_weight", 1.0),
        ))

    return types


@router.get("/models", response_model=ListModelsResponse)
async def list_models(
    cn_type: Optional[ControlNetType] = Query(None, description="按类型筛选")
):
    """
    获取可用的 ControlNet 模型列表

    返回已安装的 ControlNet 模型。

    @todo: 实现实际的模型列表查询
    """
    service = get_cn_service()
    models = service.list_models(model_type=cn_type)

    # 获取类型信息
    type_info_list = []
    for cn_type in ControlNetType:
        info = service.get_model_info(cn_type)
        type_info_list.append(ModelTypeInfo(
            type=cn_type.value,
            name=info.get("name", cn_type.value),
            description=info.get("description", ""),
            preprocessor=info.get("preprocessor", ""),
            recommended_weight=info.get("recommended_weight", 1.0),
        ))

    return ListModelsResponse(
        success=True,
        models=[m.model_dump() for m in models],
        types=type_info_list,
    )


@router.get("/processors", response_model=ProcessorsResponse)
async def list_processors():
    """
    获取可用的预处理器列表

    返回按类型分组的预处理器。

    @todo: 返回实际的预处理器列表
    """
    service = get_cn_service()
    processors = service.get_available_processors()

    return ProcessorsResponse(
        success=True,
        processors=processors,
    )


@router.post("/build-unit", response_model=ControlNetUnit)
async def build_unit(request: BuildUnitRequest):
    """
    构建 ControlNet 单元配置

    根据输入参数构建 ControlNet 单元配置。

    @todo: 实现实际的单元构建
    """
    service = get_cn_service()

    unit = service.build_unit(
        input_image=request.input_image,
        model=request.model,
        cn_type=request.cn_type,
        weight=request.weight,
        processor_res=request.processor_res,
        threshold_a=request.threshold_a,
        threshold_b=request.threshold_b,
        guidance_start=request.guidance_start,
        guidance_end=request.guidance_end,
    )

    return unit


@router.post("/generate")
async def generate_with_controlnet(request: ControlNetGenerateRequest):
    """
    使用 ControlNet 生成图像

    根据提示词和 ControlNet 单元生成图像。
    """
    from api.services.sd_service import SDService

    sd = SDService()

    # 转换 ControlNetUnit 为 dict 格式
    units = []
    for unit in request.controlnet_units:
        units.append({
            "input_image": unit.input_image,
            "module": unit.module,
            "model": unit.model,
            "weight": unit.weight,
            "guidance_start": unit.guidance_start,
            "guidance_end": unit.guidance_end,
            "processor_res": unit.processor_res,
            "threshold_a": unit.threshold_a,
            "threshold_b": unit.threshold_b,
        })

    result = sd.controlnet_txt2img(
        prompt=request.prompt,
        negative_prompt=request.negative_prompt,
        controlnet_units=units,
        seed=request.seed,
        steps=request.steps,
        cfg_scale=request.cfg_scale,
        sampler_name=request.sampler_name,
        width=request.width,
        height=request.height,
    )

    return {
        "success": True,
        "images": result.get("images", []),
        "seed": result.get("seed"),
        "info": result.get("info"),
    }


async def _do_preprocess(
    image: str,
    processor: str,
    processor_res: int = 512,
    threshold_a: float = 64.0,
    threshold_b: float = 64.0,
) -> dict:
    """图像预处理核心逻辑"""
    import httpx
    from api.core.config import get_config

    cfg = get_config()
    payload = {
        "controlnet_module": processor,
        "controlnet_input_images": [image],
        "controlnet_processor_res": processor_res,
        "controlnet_threshold_a": threshold_a,
        "controlnet_threshold_b": threshold_b,
    }

    try:
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(f"{cfg.sd.base_url}/controlnet/preprocess", json=payload)
            resp.raise_for_status()
            result = resp.json()
            return {
                "success": True,
                "processor": processor,
                "images": result.get("images", []),
            }
    except httpx.HTTPStatusError as e:
        return {
            "success": False,
            "message": f"预处理请求失败: {e.response.status_code}",
            "processor": processor,
        }
    except httpx.ConnectError:
        return {
            "success": False,
            "message": "无法连接到 SD WebUI，请确保服务已启动",
            "processor": processor,
        }
    except Exception as e:
        return {
            "success": False,
            "message": f"预处理失败: {str(e)}",
            "processor": processor,
        }


@router.post("/preprocess")
async def preprocess_image(request: PreprocessRequest):
    """
    预处理图像

    对输入图像进行预处理（如 Canny 边缘检测、深度估计等）。
    调用 SD WebUI 的 ControlNet 预处理 API。
    """
    return await _do_preprocess(
        image=request.image,
        processor=request.processor,
        processor_res=request.processor_res,
        threshold_a=request.threshold_a,
        threshold_b=request.threshold_b,
    )


@router.get("/info/{cn_type}")
async def get_type_info(cn_type: ControlNetType):
    """
    获取 ControlNet 类型的详细信息

    返回指定 ControlNet 类型的说明和推荐参数。

    @todo: 返回实际的类型信息
    """
    service = get_cn_service()
    info = service.get_model_info(cn_type)

    if not info:
        raise HTTPException(status_code=404, detail=f"未找到类型 {cn_type}")

    return {
        "success": True,
        "type": cn_type.value,
        "info": info,
    }


@router.post("/preview")
async def preview_unit(request: BuildUnitRequest):
    """
    预览 ControlNet 单元效果

    对输入图像进行预处理并返回检测图，用于调试 ControlNet 效果。
    """
    return await _do_preprocess(
        image=request.input_image,
        processor=request.module,
        processor_res=request.processor_res,
        threshold_a=request.threshold_a,
        threshold_b=request.threshold_b,
    )


# 模块导出
__all__ = ["router"]
