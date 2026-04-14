#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工作流节点定义
定义所有可用的工作流节点类型和节点注册表
"""

import asyncio
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class NodeStatus(str, Enum):
    """节点状态"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class NodeResult:
    """节点执行结果"""
    status: NodeStatus
    data: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    execution_time_ms: Optional[int] = None

    def is_success(self) -> bool:
        """是否执行成功"""
        return self.status == NodeStatus.COMPLETED

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "status": self.status.value,
            "data": self.data,
            "error": self.error,
            "execution_time_ms": self.execution_time_ms,
        }


@dataclass
class NodeConfig:
    """节点配置"""
    id: str
    type: str
    name: Optional[str] = None
    enabled: bool = True
    parameters: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    condition: Optional[str] = None  # 条件表达式
    retry_on_failure: bool = False
    max_retries: int = 3
    timeout_seconds: Optional[int] = None


class Node(ABC):
    """
    工作流节点基类
    所有工作流节点必须继承此类并实现 execute 方法
    """

    def __init__(self, config: NodeConfig):
        self.config = config
        self.name = config.name or config.id
        self.retry_count = 0

    @abstractmethod
    async def execute(self, context: "WorkflowContext") -> NodeResult:
        """
        执行节点逻辑

        Args:
            context: 工作流上下文

        Returns:
            节点执行结果
        """
        pass

    async def run(self, context: "WorkflowContext") -> NodeResult:
        """
        运行节点（带重试和超时控制）

        Args:
            context: 工作流上下文

        Returns:
            节点执行结果
        """
        if not self.config.enabled:
            logger.debug(f"节点 {self.name} 已跳过（未启用）")
            return NodeResult(status=NodeStatus.SKIPPED)

        # 检查条件
        if self.config.condition and not self._evaluate_condition(context):
            logger.debug(f"节点 {self.name} 已跳过（条件不满足）")
            return NodeResult(status=NodeStatus.SKIPPED)

        # 执行节点
        self.retry_count = 0
        while self.retry_count <= self.config.max_retries:
            try:
                if self.config.timeout_seconds:
                    result = await asyncio.wait_for(
                        self.execute(context),
                        timeout=self.config.timeout_seconds
                    )
                else:
                    result = await self.execute(context)

                if result.is_success() or not self.config.retry_on_failure:
                    return result

                # 失败重试
                self.retry_count += 1
                logger.warning(
                    f"节点 {self.name} 执行失败，重试 {self.retry_count}/{self.config.max_retries}: {result.error}"
                )

            except asyncio.TimeoutError:
                self.retry_count += 1
                logger.warning(
                    f"节点 {self.name} 执行超时，重试 {self.retry_count}/{self.config.max_retries}"
                )
                if self.retry_count > self.config.max_retries:
                    return NodeResult(
                        status=NodeStatus.FAILED,
                        error=f"执行超时（超过 {self.config.timeout_seconds} 秒）"
                    )

            except Exception as e:
                self.retry_count += 1
                logger.error(
                    f"节点 {self.name} 执行异常: {e}",
                    exc_info=True
                )
                if self.retry_count > self.config.max_retries or not self.config.retry_on_failure:
                    return NodeResult(
                        status=NodeStatus.FAILED,
                        error=str(e)
                    )

        return NodeResult(
            status=NodeStatus.FAILED,
            error=f"重试次数超过上限（{self.config.max_retries}）"
        )

    def _evaluate_condition(self, context: "WorkflowContext") -> bool:
        """
        评估条件表达式

        Args:
            context: 工作流上下文

        Returns:
            条件是否满足
        """
        try:
            # 简单的条件评估：检查变量是否为 True
            var_name = self.config.condition.strip()
            return bool(context.get(var_name, False))
        except Exception:
            return True

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "id": self.config.id,
            "type": self.config.type,
            "name": self.name,
            "enabled": self.config.enabled,
            "parameters": self.config.parameters,
            "dependencies": self.config.dependencies,
            "condition": self.config.condition,
        }


# ==================== 内置节点类型 ====================

class GenerateNode(Node):
    """图片生成节点"""

    async def execute(self, context: "WorkflowContext") -> NodeResult:
        """执行图片生成"""
        from ...services.sd_service import SDService
        import asyncio

        prompt = context.get("prompt", self.config.parameters.get("prompt", ""))
        negative_prompt = context.get("negative_prompt", self.config.parameters.get("negative_prompt", ""))
        seed = self.config.parameters.get("seed", context.get("seed", -1))
        steps = self.config.parameters.get("steps", context.get("steps", 25))
        cfg_scale = self.config.parameters.get("cfg_scale", context.get("cfg_scale", 7.0))
        width = self.config.parameters.get("width", context.get("width", 1024))
        height = self.config.parameters.get("height", context.get("height", 1024))
        sampler = self.config.parameters.get("sampler", context.get("sampler", "DPM++ 2M Karras"))

        sd_service = SDService()

        # 在线程池中调用同步 SD API（避免阻塞事件循环）
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: sd_service.txt2img(
                prompt=prompt,
                negative_prompt=negative_prompt,
                seed=seed,
                steps=steps,
                cfg_scale=cfg_scale,
                width=width,
                height=height,
                sampler_name=sampler,
            )
        )

        images = result.get("images", [])
        if images:
            return NodeResult(
                status=NodeStatus.COMPLETED,
                data={
                    "image_path": images[0],
                    "seed": result.get("seed", seed),
                }
            )
        else:
            return NodeResult(
                status=NodeStatus.FAILED,
                error=result.get("info", "生成失败")
            )


class TranslateNode(Node):
    """提示词翻译节点"""

    async def execute(self, context: "WorkflowContext") -> NodeResult:
        """执行提示词翻译"""
        from ...services.llm_service import LLMService
        import asyncio

        chinese_prompt = self.config.parameters.get("input", context.get("chinese_prompt", ""))

        llm_service = LLMService()
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, lambda: llm_service.translate_prompt(chinese_prompt))

        if result.get("positive"):
            context.set("prompt", result["positive"])
            context.set("negative_prompt", result.get("negative", ""))
            return NodeResult(
                status=NodeStatus.COMPLETED,
                data={
                    "prompt": result["positive"],
                    "negative_prompt": result.get("negative", ""),
                }
            )
        else:
            return NodeResult(
                status=NodeStatus.FAILED,
                error="翻译失败"
            )


class UpscaleNode(Node):
    """图片放大节点"""

    async def execute(self, context: "WorkflowContext") -> NodeResult:
        """执行图片放大"""
        from ...services.postprocess_service import PostProcessService

        input_path = self.config.parameters.get("input_path", context.get("last_image_path"))
        scale = self.config.parameters.get("scale", self.config.parameters.get("scale_factor", 2))

        if not input_path:
            return NodeResult(
                status=NodeStatus.FAILED,
                error="未找到输入图片"
            )

        pp_service = PostProcessService()
        result = pp_service.upscale(input_path, scale=scale)

        if result.get("output_path") and not result.get("error"):
            return NodeResult(
                status=NodeStatus.COMPLETED,
                data={
                    "upscaled_path": result.get("output_path"),
                }
            )
        else:
            return NodeResult(
                status=NodeStatus.FAILED,
                error=result.get("error", "放大失败")
            )


class SaveNode(Node):
    """保存结果节点"""

    async def execute(self, context: "WorkflowContext") -> NodeResult:
        """执行保存操作（通过 GalleryService）"""
        from ...services.gallery_service import get_gallery_service
        from ...models.generation import GenerationParameters
        import asyncio

        params = GenerationParameters(
            prompt=context.get("prompt", ""),
            negative_prompt=context.get("negative_prompt", ""),
            seed=context.get("seed", -1),
            steps=context.get("steps", 25),
            cfg_scale=context.get("cfg_scale", 7.0),
            width=context.get("width", 1024),
            height=context.get("height", 1024),
            sampler_name=context.get("sampler", "DPM++ 2M Karras"),
            model=context.get("model", "unknown"),
        )

        svc = get_gallery_service()
        loop = asyncio.get_event_loop()
        gen = await loop.run_in_executor(None, lambda: svc.create(params))

        image_path = context.get("last_image_path")
        if image_path and gen:
            await loop.run_in_executor(
                None,
                lambda: svc.attach_image(gen.id, image_path)
            )

        return NodeResult(
            status=NodeStatus.COMPLETED,
            data={"saved": True, "generation_id": gen.id if gen else None}
        )



class ControlNetNode(Node):
    """ControlNet 生成节点"""

    async def execute(self, context: "WorkflowContext") -> NodeResult:
        """执行 ControlNet 生成"""
        from ...services.sd_service import SDService
        import asyncio

        prompt = context.get("prompt", self.config.parameters.get("prompt", ""))
        negative_prompt = context.get(
            "negative_prompt", self.config.parameters.get("negative_prompt", "")
        )
        control_image = self.config.parameters.get(
            "control_image", context.get("control_image")
        )
        control_type = self.config.parameters.get("control_type", "canny")
        strength = self.config.parameters.get("strength", 1.0)
        guidance_start = self.config.parameters.get("guidance_start", 0.0)
        guidance_end = self.config.parameters.get("guidance_end", 1.0)
        seed = self.config.parameters.get("seed", context.get("seed", -1))
        steps = self.config.parameters.get("steps", context.get("steps", 25))
        cfg_scale = self.config.parameters.get("cfg_scale", context.get("cfg_scale", 7.0))
        width = self.config.parameters.get("width", context.get("width", 1024))
        height = self.config.parameters.get("height", context.get("height", 1024))

        if not control_image:
            return NodeResult(status=NodeStatus.FAILED, error="未提供 control_image")

        sd_service = SDService()
        loop = asyncio.get_event_loop()

        result = await loop.run_in_executor(
            None,
            lambda: sd_service.controlnet_txt2img(
                prompt=prompt,
                negative_prompt=negative_prompt,
                control_image=control_image,
                control_type=control_type,
                strength=strength,
                guidance_start=guidance_start,
                guidance_end=guidance_end,
                seed=seed,
                steps=steps,
                cfg_scale=cfg_scale,
                width=width,
                height=height,
            ),
        )

        images = result.get("images", [])
        if images:
            context.set("last_image_path", images[0])
            return NodeResult(
                status=NodeStatus.COMPLETED,
                data={"image_path": images[0], "seed": result.get("seed", seed)},
            )
        else:
            return NodeResult(status=NodeStatus.FAILED, error=result.get("info", "ControlNet 生成失败"))


class BatchGenerateNode(Node):
    """批量生成节点"""

    async def execute(self, context: "WorkflowContext") -> NodeResult:
        """执行批量图片生成"""
        from ...services.sd_service import SDService
        import asyncio

        count = self.config.parameters.get("count", 4)
        prompt = context.get("prompt", self.config.parameters.get("prompt", ""))
        negative_prompt = context.get(
            "negative_prompt", self.config.parameters.get("negative_prompt", "")
        )
        seed = self.config.parameters.get("seed", context.get("seed", -1))
        steps = self.config.parameters.get("steps", context.get("steps", 25))
        cfg_scale = self.config.parameters.get("cfg_scale", context.get("cfg_scale", 7.0))
        width = self.config.parameters.get("width", context.get("width", 1024))
        height = self.config.parameters.get("height", context.get("height", 1024))
        sampler = self.config.parameters.get(
            "sampler", context.get("sampler", "DPM++ 2M Karras")
        )

        if count < 1:
            return NodeResult(status=NodeStatus.FAILED, error="count 必须 >= 1")

        sd_service = SDService()
        loop = asyncio.get_event_loop()

        def generate_one(idx: int):
            return sd_service.txt2img(
                prompt=prompt,
                negative_prompt=negative_prompt,
                seed=seed + idx if seed != -1 else -1,
                steps=steps,
                cfg_scale=cfg_scale,
                width=width,
                height=height,
                sampler_name=sampler,
            )

        tasks = [loop.run_in_executor(None, generate_one, i) for i in range(count)]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        images = []
        for r in results:
            if isinstance(r, dict) and r.get("images"):
                images.extend(r["images"])

        if images:
            context.set("last_image_path", images[0])
            return NodeResult(
                status=NodeStatus.COMPLETED,
                data={"images": images, "count": len(images)},
            )
        else:
            return NodeResult(status=NodeStatus.FAILED, error="批量生成失败")


class InterrogateNode(Node):
    """图片反推提示词节点（CLIP interrogator）"""

    async def execute(self, context: "WorkflowContext") -> NodeResult:
        """执行图片反推"""
        from ...services.sd_service import SDService
        import asyncio

        image_path = self.config.parameters.get(
            "image_path", context.get("last_image_path")
        )
        interrogator = self.config.parameters.get("interrogator", "clip")

        if not image_path:
            return NodeResult(status=NodeStatus.FAILED, error="未提供 image_path")

        sd_service = SDService()
        loop = asyncio.get_event_loop()

        result = await loop.run_in_executor(
            None, lambda: sd_service.interrogate(image_path=image_path, interrogator=interrogator)
        )

        if result.get("caption"):
            context.set("prompt", result["caption"])
            return NodeResult(
                status=NodeStatus.COMPLETED,
                data={"caption": result["caption"], "interrogator": interrogator},
            )
        else:
            return NodeResult(
                status=NodeStatus.FAILED,
                error=result.get("error", "图片反推失败"),
            )


# ==================== 节点注册表 ====================

class NodeRegistry:
    """节点注册表"""

    _node_types: Dict[str, type] = {
        "generate": GenerateNode,
        "translate": TranslateNode,
        "upscale": UpscaleNode,
        "save": SaveNode,
        "controlnet": ControlNetNode,
        "batch_generate": BatchGenerateNode,
        "interrogate": InterrogateNode,
    }

    @classmethod
    def register(cls, node_type: str, node_class: type):
        """注册新节点类型"""
        cls._node_types[node_type] = node_class

    @classmethod
    def unregister(cls, node_type: str):
        """注销节点类型"""
        cls._node_types.pop(node_type, None)

    @classmethod
    def create(cls, config: NodeConfig) -> Optional[Node]:
        """创建节点实例"""
        node_class = cls._node_types.get(config.type)
        if node_class:
            return node_class(config)
        return None

    @classmethod
    def get_registered_types(cls) -> List[str]:
        """获取所有已注册的节点类型"""
        return list(cls._node_types.keys())


def register_node(node_type: str):
    """
    节点类型注册装饰器

    用法:
        @register_node("my_custom_node")
        class MyCustomNode(Node):
            ...
    """
    def decorator(node_class: type):
        NodeRegistry.register(node_type, node_class)
        return node_class
    return decorator
