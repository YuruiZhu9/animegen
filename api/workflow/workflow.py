#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工作流引擎核心
定义工作流、上下文和执行引擎
"""

import asyncio
import time
import logging
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
from datetime import datetime

from .nodes import Node, NodeRegistry, NodeResult, NodeStatus, NodeConfig

logger = logging.getLogger(__name__)


@dataclass
class WorkflowContext:
    """
    工作流上下文
    在节点之间传递数据
    """
    _data: Dict[str, Any] = field(default_factory=dict)
    _metadata: Dict[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        """获取值"""
        return self._data.get(key, default)

    def set(self, key: str, value: Any):
        """设置值"""
        self._data[key] = value

    def update(self, data: Dict[str, Any]):
        """批量更新"""
        self._data.update(data)

    def get_metadata(self, key: str, default: Any = None) -> Any:
        """获取元数据"""
        return self._metadata.get(key, default)

    def set_metadata(self, key: str, value: Any):
        """设置元数据"""
        self._metadata[key] = value

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "data": self._data.copy(),
            "metadata": self._metadata.copy(),
        }


@dataclass
class WorkflowResult:
    """工作流执行结果"""
    success: bool
    node_results: Dict[str, NodeResult] = field(default_factory=dict)
    context: Optional[WorkflowContext] = None
    error: Optional[str] = None
    execution_time_ms: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "success": self.success,
            "node_results": {
                k: v.to_dict() for k, v in self.node_results.items()
            },
            "context": self.context.to_dict() if self.context else None,
            "error": self.error,
            "execution_time_ms": self.execution_time_ms,
        }


@dataclass
class WorkflowConfig:
    """工作流配置"""
    id: str
    name: str
    description: Optional[str] = None
    version: str = "1.0.0"
    nodes: List[Dict[str, Any]] = field(default_factory=list)
    # 全局参数
    parameters: Dict[str, Any] = field(default_factory=dict)
    # 执行选项
    max_parallel_nodes: int = 1
    stop_on_failure: bool = True
    timeout_seconds: Optional[int] = None


class Workflow:
    """
    工作流定义
    由多个节点组成的有向无环图（DAG）
    """

    def __init__(self, config: WorkflowConfig):
        self.config = config
        self.nodes: Dict[str, Node] = {}
        self._build_nodes()

    def _build_nodes(self):
        """构建节点实例"""
        for node_config in self.config.nodes:
            node_cfg = NodeConfig(
                id=node_config.get("id"),
                type=node_config.get("type"),
                name=node_config.get("name"),
                enabled=node_config.get("enabled", True),
                parameters=node_config.get("parameters", {}),
                dependencies=node_config.get("dependencies", []),
                condition=node_config.get("condition"),
                retry_on_failure=node_config.get("retry_on_failure", False),
                max_retries=node_config.get("max_retries", 3),
                timeout_seconds=node_config.get("timeout_seconds"),
            )
            node = NodeRegistry.create(node_cfg)
            if node:
                self.nodes[node_cfg.id] = node
            else:
                logger.warning(f"未知的节点类型: {node_cfg.type}")

    def _get_execution_order(self) -> List[List[str]]:
        """
        获取节点执行顺序（拓扑排序）

        Returns:
            节点 ID 分层列表，每层的节点可以并行执行
        """
        # 构建依赖图
        in_degree = {node_id: 0 for node_id in self.nodes}
        adj = {node_id: [] for node_id in self.nodes}

        for node_id, node in self.nodes.items():
            for dep in node.config.dependencies:
                if dep in adj:
                    adj[dep].append(node_id)
                    in_degree[node_id] += 1

        # 拓扑排序
        order = []
        current_level = [node_id for node_id, degree in in_degree.items() if degree == 0]

        while current_level:
            order.append(current_level)
            next_level = []

            for node_id in current_level:
                for neighbor in adj[node_id]:
                    in_degree[neighbor] -= 1
                    if in_degree[neighbor] == 0:
                        next_level.append(neighbor)

            current_level = next_level

        return order

    async def execute(
        self,
        context: Optional[WorkflowContext] = None,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> WorkflowResult:
        """
        执行工作流

        Args:
            context: 工作流上下文
            overrides: 参数覆盖

        Returns:
            工作流执行结果
        """
        start_time = time.time()
        context = context or WorkflowContext()

        # 应用参数覆盖
        if overrides:
            for key, value in overrides.items():
                context.set(key, value)

        # 应用全局参数
        for key, value in self.config.parameters.items():
            if key not in context._data:
                context.set(key, value)

        node_results: Dict[str, NodeResult] = {}
        execution_order = self._get_execution_order()

        logger.info(f"开始执行工作流: {self.config.name}")

        try:
            for level, level_nodes in enumerate(execution_order):
                logger.debug(f"执行第 {level + 1} 层节点: {level_nodes}")

                # 并行执行同层节点
                tasks = []
                for node_id in level_nodes:
                    node = self.nodes.get(node_id)
                    if node:
                        tasks.append(self._run_node(node, context))

                # 等待本层所有节点完成
                level_results = await asyncio.gather(*tasks, return_exceptions=True)

                # 处理结果
                for node_id, result in zip(level_nodes, level_results):
                    if isinstance(result, Exception):
                        node_results[node_id] = NodeResult(
                            status=NodeStatus.FAILED,
                            error=str(result)
                        )
                    else:
                        node_results[node_id] = result

                    # 更新上下文
                    if node_results[node_id].data:
                        context.update(node_results[node_id].data)

                    # 保存最后生成的图片路径
                    if node_results[node_id].data.get("image_path"):
                        context.set("last_image_path", node_results[node_id].data["image_path"])

                    # 检查是否失败
                    if (node_results[node_id].status == NodeStatus.FAILED and
                            self.config.stop_on_failure):
                        logger.error(f"节点 {node_id} 失败，停止工作流执行")
                        return WorkflowResult(
                            success=False,
                            node_results=node_results,
                            context=context,
                            error=f"节点 {node_id} 执行失败: {node_results[node_id].error}",
                        )

            execution_time = int((time.time() - start_time) * 1000)
            logger.info(f"工作流 {self.config.name} 执行完成，耗时 {execution_time}ms")

            return WorkflowResult(
                success=True,
                node_results=node_results,
                context=context,
                execution_time_ms=execution_time,
            )

        except Exception as e:
            execution_time = int((time.time() - start_time) * 1000)
            logger.error(f"工作流执行异常: {e}", exc_info=True)
            return WorkflowResult(
                success=False,
                node_results=node_results,
                context=context,
                error=str(e),
                execution_time_ms=execution_time,
            )

    async def _run_node(self, node: Node, context: WorkflowContext) -> NodeResult:
        """运行单个节点"""
        logger.debug(f"执行节点: {node.name}")
        return await node.run(context)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "id": self.config.id,
            "name": self.config.name,
            "description": self.config.description,
            "version": self.config.version,
            "parameters": self.config.parameters,
            "nodes": [node.to_dict() for node in self.nodes.values()],
        }


class WorkflowEngine:
    """
    工作流引擎
    负责管理和执行工作流
    """

    def __init__(self):
        self.workflows: Dict[str, Workflow] = {}
        self._execution_history: List[Dict[str, Any]] = []

    def register_workflow(self, workflow: Workflow):
        """注册工作流"""
        self.workflows[workflow.config.id] = workflow
        logger.info(f"已注册工作流: {workflow.config.name} ({workflow.config.id})")

    def unregister_workflow(self, workflow_id: str):
        """注销工作流"""
        self.workflows.pop(workflow_id, None)

    def get_workflow(self, workflow_id: str) -> Optional[Workflow]:
        """获取工作流"""
        return self.workflows.get(workflow_id)

    def list_workflows(self) -> List[Dict[str, Any]]:
        """列出所有工作流"""
        return [wf.to_dict() for wf in self.workflows.values()]

    async def execute(
        self,
        workflow_id: str,
        context: Optional[WorkflowContext] = None,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> WorkflowResult:
        """
        执行指定工作流

        Args:
            workflow_id: 工作流 ID
            context: 工作流上下文
            overrides: 参数覆盖

        Returns:
            工作流执行结果
        """
        workflow = self.get_workflow(workflow_id)
        if not workflow:
            return WorkflowResult(
                success=False,
                error=f"工作流不存在: {workflow_id}"
            )

        result = await workflow.execute(context, overrides)

        # 记录执行历史
        self._execution_history.append({
            "workflow_id": workflow_id,
            "timestamp": datetime.utcnow().isoformat(),
            "success": result.success,
            "execution_time_ms": result.execution_time_ms,
        })

        # 限制历史记录数量
        if len(self._execution_history) > 100:
            self._execution_history = self._execution_history[-100:]

        return result

    def get_execution_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """获取执行历史"""
        return self._execution_history[-limit:]


# 全局工作流引擎实例
workflow_engine = WorkflowEngine()
