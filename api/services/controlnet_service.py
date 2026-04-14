#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ControlNet 服务模块
提供 ControlNet 模型管理、参数构建、API 调用封装
"""

from pathlib import Path
from typing import Optional, List, Dict, Any, Union
from enum import Enum
from pydantic import BaseModel, Field
import yaml


# ============================================================================
# ControlNet 类型枚举
# ============================================================================

class ControlNetType(str, Enum):
    """ControlNet 模型类型"""
    CANNY = "canny"           # 边缘检测
    DEPTH = "depth"           # 深度估计
    OPENPOSE = "openpose"     # 姿态检测
    SEGMENTATION = "seg"      # 语义分割
    LINEART = "lineart"       # 线稿
    SOBAEL = "scribble"       # 涂鸦
    NORMAL_MAP = "normal"     # 法线图
    SHAPE = "shape"           # 形状/轮廓


class Preprocessor(str, Enum):
    """预处理器枚举"""
    # Canny
    CANNY = "canny"
    # Depth
    DEPTH_MIDAS = "depth_midas"
    DEPTH_LERES = "depth_leres"
    # OpenPose
    OPENPOSE = "openpose"
    OPENPOSE_HAND = "openpose_hand"
    OPENPOSE_FACE = "openpose_face"
    OPENPOSE_FULL = "openpose_full"
    # Segmentation
    SEG_OFNET = "seg_ofnet"
    SEG_UFNET = "seg_ufnet"
    # Lineart
    LINEART = "lineart"
    LINEART_COARSE = "lineart_coarse"
    LINEART_REALISTIC = "lineart_realistic"
    # Scribble
    SCRIBBLE = "scribble"
    SCRIBbble_HED = "scribble_hed"
    # Normal
    NORMAL_MIDAS = "normal_midas"
    # Shape
    SHAPE = "shape"


# ============================================================================
# Pydantic 模型
# ============================================================================

class ControlNetModel(BaseModel):
    """ControlNet 模型信息"""
    name: str = Field(..., description="模型名称")
    type: ControlNetType = Field(..., description="模型类型")
    path: str = Field(..., description="模型文件路径")
    preprocessor: Preprocessor = Field(..., description="默认预处理器")
    alias: Optional[str] = Field(None, description="别名")
    is_active: bool = Field(True, description="是否可用")
    resolution: int = Field(512, description="推荐分辨率")


class ControlNetUnit(BaseModel):
    """ControlNet 单元配置"""
    # 基础配置
    enabled: bool = Field(True, description="是否启用")
    module: str = Field(..., description="预处理器模块名称")
    model: str = Field(..., description="模型文件名")

    # 输入图像
    input_image: str = Field(..., description="输入图像 (Base64)")

    # 权重参数
    weight: float = Field(1.0, ge=0.0, le=2.0, description="ControlNet 权重")
    guidance_start: float = Field(0.0, ge=0.0, le=1.0, description="引导起始步")
    guidance_end: float = Field(1.0, ge=0.0, le=1.0, description="引导结束步")

    # 预处理参数
    processor_res: int = Field(512, ge=64, le=2048, description="预处理器分辨率")
    threshold_a: float = Field(64.0, description="阈值 A (用于 canny 等)")
    threshold_b: float = Field(64.0, description="阈值 B")

    # 高级选项
    resize_mode: str = Field("resize", description="缩放模式: resize/inner_fit/outer_fit")
    loopback: bool = Field(False, description="循环反馈")


class ControlNetConfig(BaseModel):
    """ControlNet 配置"""
    max_units: int = Field(3, description="最大同时使用的 ControlNet 单元数")
    allow_script_control: bool = Field(True, description="允许脚本控制")
    no_detectmap: bool = Field(False, description="不保存检测图")


# ============================================================================
# ControlNet 服务类
# ============================================================================

class ControlNetService:
    """
    ControlNet 服务类

    提供:
    - 模型扫描与管理
    - 参数构建
    - SD API 调用封装
    """

    # 默认模型目录
    DEFAULT_MODEL_DIR = "models/controlnet"

    # 预处理器映射
    PREPROCESSOR_MAP = {
        ControlNetType.CANNY: Preprocessor.CANNY,
        ControlNetType.DEPTH: Preprocessor.DEPTH_MIDAS,
        ControlNetType.OPENPOSE: Preprocessor.OPENPOSE,
        ControlNetType.SEGMENTATION: Preprocessor.SEG_OFNET,
        ControlNetType.LINEART: Preprocessor.LINEART,
        ControlNetType.SOBAEL: Preprocessor.SCRIBBLE,
        ControlNetType.NORMAL_MAP: Preprocessor.NORMAL_MIDAS,
        ControlNetType.SHAPE: Preprocessor.SHAPE,
    }

    def __init__(self, model_dir: Optional[Union[str, Path]] = None):
        """
        初始化 ControlNet 服务

        Args:
            model_dir: ControlNet 模型目录
        """
        self.project_root = Path(__file__).parent.parent.parent
        self.model_dir = Path(model_dir) if model_dir else self.project_root / self.DEFAULT_MODEL_DIR

        self._models: Dict[str, ControlNetModel] = {}
        self._scan_models()

    def _scan_models(self):
        """扫描 ControlNet 模型目录"""
        if not self.model_dir.exists():
            return

        # 从文件名推断模型类型
        type_hints = {
            "canny": ControlNetType.CANNY,
            "depth": ControlNetType.DEPTH,
            "openpose": ControlNetType.OPENPOSE,
            "seg": ControlNetType.SEGMENTATION,
            "lineart": ControlNetType.LINEART,
            "scribble": ControlNetType.SOBAEL,
            "normal": ControlNetType.NORMAL_MAP,
            "tile": ControlNetType.CANNY,  # tile 也用 canny 预处理
            "softedge": ControlNetType.CANNY,
        }

        preprocessor_hints = {
            "canny": Preprocessor.CANNY,
            "depth": Preprocessor.DEPTH_MIDAS,
            "openpose": Preprocessor.OPENPOSE,
            "seg": Preprocessor.SEG_OFNET,
            "lineart": Preprocessor.LINEART,
            "scribble": Preprocessor.SCRIBBLE,
            "normal": Preprocessor.NORMAL_MIDAS,
            "tile": Preprocessor.CANNY,
            "softedge": Preprocessor.CANNY,
        }

        for model_file in self.model_dir.glob("*.pth"):
            name = model_file.stem
            # 从文件名推断类型
            cn_type = ControlNetType.CANNY
            preprocessor = Preprocessor.CANNY
            for hint, ctype in type_hints.items():
                if hint in name.lower():
                    cn_type = ctype
                    preprocessor = preprocessor_hints.get(hint, Preprocessor.CANNY)
                    break

            self._models[name] = ControlNetModel(
                name=name,
                type=cn_type,
                path=str(model_file),
                preprocessor=preprocessor,
                alias=name,
                is_active=True,
            )

    def list_models(self, model_type: Optional[ControlNetType] = None) -> List[ControlNetModel]:
        """
        列出可用的 ControlNet 模型

        Args:
            model_type: 可选，按类型筛选

        Returns:
            模型列表
        """
        models = list(self._models.values())

        if model_type:
            models = [m for m in models if m.type == model_type]

        return models

    def get_model(self, name: str) -> Optional[ControlNetModel]:
        """
        获取指定模型

        Args:
            name: 模型名称

        Returns:
            模型信息，不存在返回 None
        """
        return self._models.get(name)

    def get_preprocessor(self, cn_type: ControlNetType) -> Preprocessor:
        """
        获取 ControlNet 类型对应的默认预处理器

        Args:
            cn_type: ControlNet 类型

        Returns:
            预处理器
        """
        return self.PREPROCESSOR_MAP.get(cn_type, Preprocessor.CANNY)

    def build_unit(
        self,
        input_image: str,
        model: str,
        cn_type: ControlNetType = ControlNetType.CANNY,
        weight: float = 1.0,
        processor_res: int = 512,
        **kwargs
    ) -> ControlNetUnit:
        """
        构建 ControlNet 单元配置

        Args:
            input_image: 输入图像 (Base64)
            model: 模型名称
            cn_type: ControlNet 类型
            weight: 权重
            processor_res: 预处理器分辨率
            **kwargs: 其他参数

        Returns:
            ControlNetUnit 配置
        """
        preprocessor = self.get_preprocessor(cn_type)

        return ControlNetUnit(
            module=preprocessor.value,
            model=model,
            input_image=input_image,
            weight=weight,
            processor_res=processor_res,
            **kwargs
        )

    def build_payload(
        self,
        prompt: str,
        negative_prompt: str,
        controlnet_units: List[ControlNetUnit],
        **generation_params
    ) -> Dict[str, Any]:
        """
        构建 SD API 请求 payload

        Args:
            prompt: 正面提示词
            negative_prompt: 负面提示词
            controlnet_units: ControlNet 单元列表
            **generation_params: 其他生成参数

        Returns:
            API 请求 payload
        """
        # ControlNet 参数
        args_list = []
        for unit in controlnet_units:
            if not unit.enabled:
                continue

            args = {
                "input_image": unit.input_image,
                "module": unit.module,
                "model": unit.model,
                "weight": unit.weight,
                "guidance_start": unit.guidance_start,
                "guidance_end": unit.guidance_end,
                "processor_res": unit.processor_res,
                "threshold_a": unit.threshold_a,
                "threshold_b": unit.threshold_b,
                "resize_mode": unit.resize_mode,
                "loopback": unit.loopback,
            }
            args_list.append(args)

        # 基础生成参数
        payload = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": generation_params.get("width", 1024),
            "height": generation_params.get("height", 1024),
            "steps": generation_params.get("steps", 25),
            "cfg_scale": generation_params.get("cfg_scale", 7.0),
            "sampler_name": generation_params.get("sampler_name", "DPM++ 2M Karras"),
            "seed": generation_params.get("seed", -1),
            "batch_size": generation_params.get("batch_size", 1),
        }

        # 添加 ControlNet 参数
        # 注意: AUTOMATIC1111 WebUI 使用不同的扩展格式
        # 这里提供两种格式

        # 格式 1: 直接参数 (适用于内置 ControlNet 支持)
        payload["alwayson_scripts"] = {
            "controlnet": {
                "args": args_list
            }
        }

        return payload

    def apply_txt2img(
        self,
        sd_service,
        prompt: str,
        negative_prompt: str,
        controlnet_units: List[ControlNetUnit],
        **generation_params
    ) -> Dict[str, Any]:
        """
        应用 ControlNet 进行 txt2img

        Args:
            sd_service: SDService 实例
            prompt: 正面提示词
            negative_prompt: 负面提示词
            controlnet_units: ControlNet 单元列表
            **generation_params: 生成参数

        Returns:
            生成结果
        """
        units = [unit.model_dump() for unit in controlnet_units]
        return sd_service.controlnet_txt2img(
            prompt=prompt,
            negative_prompt=negative_prompt,
            controlnet_units=units,
            **generation_params
        )

    def get_available_processors(self) -> Dict[str, List[str]]:
        """
        获取可用的预处理器列表

        Returns:
            按类型分组的预处理器
        """
        return {
            "canny": ["canny"],
            "depth": ["depth_midas", "depth_leres"],
            "openpose": ["openpose", "openpose_hand", "openpose_face", "openpose_full"],
            "segmentation": ["seg_ofnet", "seg_ufnet"],
            "lineart": ["lineart", "lineart_coarse", "lineart_realistic"],
            "scribble": ["scribble", "scribble_hed"],
            "normal": ["normal_midas"],
            "shape": ["shape"],
        }

    def get_model_info(self, model_type: ControlNetType) -> Dict[str, Any]:
        """
        获取模型类型的信息

        Args:
            model_type: ControlNet 类型

        Returns:
            模型类型信息
        """
        info_map = {
            ControlNetType.CANNY: {
                "name": "Canny Edge",
                "description": "边缘检测，适合轮廓控制",
                "preprocessor": "canny",
                "recommended_weight": 1.0,
            },
            ControlNetType.DEPTH: {
                "name": "Depth",
                "description": "深度估计，控制空间关系",
                "preprocessor": "depth_midas",
                "recommended_weight": 0.8,
            },
            ControlNetType.OPENPOSE: {
                "name": "OpenPose",
                "description": "人体姿态检测",
                "preprocessor": "openpose",
                "recommended_weight": 1.0,
            },
            ControlNetType.SEGMENTATION: {
                "name": "Segmentation",
                "description": "语义分割",
                "preprocessor": "seg_ofnet",
                "recommended_weight": 0.9,
            },
            ControlNetType.LINEART: {
                "name": "Lineart",
                "description": "线稿提取",
                "preprocessor": "lineart",
                "recommended_weight": 1.0,
            },
            ControlNetType.SOBAEL: {
                "name": "Scribble",
                "description": "涂鸦/手绘风格",
                "preprocessor": "scribble",
                "recommended_weight": 1.0,
            },
            ControlNetType.NORMAL_MAP: {
                "name": "Normal Map",
                "description": "法线图",
                "preprocessor": "normal_midas",
                "recommended_weight": 0.8,
            },
            ControlNetType.SHAPE: {
                "name": "Shape",
                "description": "形状/轮廓",
                "preprocessor": "shape",
                "recommended_weight": 1.0,
            },
        }

        return info_map.get(model_type, {})


# ============================================================================
# 便捷函数
# ============================================================================

def get_controlnet_service(model_dir: Optional[Union[str, Path]] = None) -> ControlNetService:
    """
    获取 ControlNet 服务实例

    Args:
        model_dir: 模型目录

    Returns:
        ControlNetService 实例
    """
    return ControlNetService(model_dir=model_dir)


# 模块导出
__all__ = [
    # 枚举
    "ControlNetType",
    "Preprocessor",
    # 模型
    "ControlNetModel",
    "ControlNetUnit",
    "ControlNetConfig",
    # 服务类
    "ControlNetService",
    "get_controlnet_service",
]
