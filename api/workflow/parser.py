#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工作流 DSL 解析器
从 YAML 文件解析工作流定义
"""

import yaml
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

from .workflow import Workflow, WorkflowConfig
from .nodes import NodeRegistry, register_node

logger = logging.getLogger(__name__)


class WorkflowParser:
    """
    工作流解析器
    从 YAML 文件或字典解析工作流定义
    """

    def __init__(self, project_root: Optional[str] = None):
        self.project_root = Path(project_root) if project_root else None

    def parse_file(self, file_path: str) -> Workflow:
        """
        从 YAML 文件解析工作流

        Args:
            file_path: YAML 文件路径

        Returns:
            工作流实例
        """
        if self.project_root:
            file_path = self.project_root / file_path

        with open(file_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        return self.parse_dict(data)

    def parse_dict(self, data: Dict[str, Any]) -> Workflow:
        """
        从字典解析工作流

        Args:
            data: 工作流定义字典

        Returns:
            工作流实例
        """
        # 解析基本信息
        config = WorkflowConfig(
            id=data.get("id", "unnamed"),
            name=data.get("name", "Unnamed Workflow"),
            description=data.get("description"),
            version=data.get("version", "1.0.0"),
            parameters=data.get("parameters", {}),
        )

        # 解析执行选项
        if "execution" in data:
            execution = data["execution"]
            config.max_parallel_nodes = execution.get("max_parallel_nodes", 1)
            config.stop_on_failure = execution.get("stop_on_failure", True)
            config.timeout_seconds = execution.get("timeout_seconds")

        # 解析节点
        nodes_data = data.get("nodes", [])
        config.nodes = nodes_data

        return Workflow(config)

    def parse_directory(self, directory: str) -> List[Workflow]:
        """
        解析目录中的所有工作流文件

        Args:
            directory: 工作流目录

        Returns:
            工作流列表
        """
        if self.project_root:
            directory = self.project_root / directory

        workflows = []
        dir_path = Path(directory)

        if not dir_path.exists():
            logger.warning(f"工作流目录不存在: {directory}")
            return workflows

        for file_path in dir_path.glob("*.yaml"):
            try:
                workflow = self.parse_file(str(file_path))
                workflows.append(workflow)
                logger.info(f"已加载工作流: {workflow.config.name} ({file_path.name})")
            except Exception as e:
                logger.error(f"加载工作流失败 {file_path.name}: {e}")

        for file_path in dir_path.glob("*.yml"):
            try:
                workflow = self.parse_file(str(file_path))
                workflows.append(workflow)
                logger.info(f"已加载工作流: {workflow.config.name} ({file_path.name})")
            except Exception as e:
                logger.error(f"加载工作流失败 {file_path.name}: {e}")

        return workflows

    def export_dict(self, workflow: Workflow) -> Dict[str, Any]:
        """
        将工作流导出为字典

        Args:
            workflow: 工作流实例

        Returns:
            工作流定义字典
        """
        data = {
            "id": workflow.config.id,
            "name": workflow.config.name,
            "description": workflow.config.description,
            "version": workflow.config.version,
            "parameters": workflow.config.parameters,
            "execution": {
                "max_parallel_nodes": workflow.config.max_parallel_nodes,
                "stop_on_failure": workflow.config.stop_on_failure,
                "timeout_seconds": workflow.config.timeout_seconds,
            },
            "nodes": workflow.config.nodes,
        }

        return data

    def save_file(self, workflow: Workflow, file_path: str):
        """
        将工作流保存为 YAML 文件

        Args:
            workflow: 工作流实例
            file_path: 输出文件路径
        """
        if self.project_root:
            file_path = self.project_root / file_path

        data = self.export_dict(workflow)

        with open(file_path, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, allow_unicode=True, default_flow_style=False)

        logger.info(f"工作流已保存: {file_path}")


# 内置工作流模板

BUILTIN_WORKFLOWS = {
    "simple_generate": {
        "id": "simple_generate",
        "name": "简单生成",
        "description": "基础的文本生成图片工作流",
        "version": "1.0.0",
        "parameters": {
            "prompt": "",
            "negative_prompt": "lowres, bad anatomy, bad hands, text, error",
            "width": 512,
            "height": 768,
            "steps": 20,
            "cfg_scale": 7.0,
            "sampler": "euler_a",
            "seed": -1,
        },
        "execution": {
            "max_parallel_nodes": 1,
            "stop_on_failure": True,
        },
        "nodes": [
            {
                "id": "generate",
                "type": "generate",
                "name": "生成图片",
                "enabled": True,
                "parameters": {},
                "dependencies": [],
            },
            {
                "id": "save",
                "type": "save",
                "name": "保存记录",
                "enabled": True,
                "parameters": {},
                "dependencies": ["generate"],
            },
        ],
    },
    "translate_and_generate": {
        "id": "translate_and_generate",
        "name": "翻译并生成",
        "description": "将中文提示词翻译后生成图片",
        "version": "1.0.0",
        "parameters": {
            "chinese_prompt": "",
            "negative_prompt": "lowres, bad anatomy, bad hands, text, error",
            "width": 512,
            "height": 768,
            "steps": 20,
            "cfg_scale": 7.0,
            "sampler": "euler_a",
            "seed": -1,
        },
        "execution": {
            "max_parallel_nodes": 1,
            "stop_on_failure": True,
        },
        "nodes": [
            {
                "id": "translate",
                "type": "translate",
                "name": "翻译提示词",
                "enabled": True,
                "parameters": {
                    "input": "{{chinese_prompt}}",
                },
                "dependencies": [],
            },
            {
                "id": "generate",
                "type": "generate",
                "name": "生成图片",
                "enabled": True,
                "parameters": {},
                "dependencies": ["translate"],
            },
            {
                "id": "save",
                "type": "save",
                "name": "保存记录",
                "enabled": True,
                "parameters": {},
                "dependencies": ["generate"],
            },
        ],
    },
    "generate_and_upscale": {
        "id": "generate_and_upscale",
        "name": "生成并放大",
        "description": "生成图片后进行 2 倍放大",
        "version": "1.0.0",
        "parameters": {
            "prompt": "",
            "negative_prompt": "lowres, bad anatomy, bad hands, text, error",
            "width": 512,
            "height": 768,
            "steps": 20,
            "cfg_scale": 7.0,
            "sampler": "euler_a",
            "seed": -1,
            "upscale_scale": 2,
        },
        "execution": {
            "max_parallel_nodes": 1,
            "stop_on_failure": True,
        },
        "nodes": [
            {
                "id": "generate",
                "type": "generate",
                "name": "生成图片",
                "enabled": True,
                "parameters": {},
                "dependencies": [],
            },
            {
                "id": "upscale",
                "type": "upscale",
                "name": "放大图片",
                "enabled": True,
                "parameters": {
                    "scale_factor": "{{upscale_scale}}",
                },
                "dependencies": ["generate"],
            },
            {
                "id": "save",
                "type": "save",
                "name": "保存记录",
                "enabled": True,
                "parameters": {},
                "dependencies": ["upscale"],
            },
        ],
    },
}


def create_builtin_workflows() -> List[Workflow]:
    """创建所有内置工作流"""
    parser = WorkflowParser()
    workflows = []

    for name, data in BUILTIN_WORKFLOWS.items():
        try:
            workflow = parser.parse_dict(data)
            workflows.append(workflow)
        except Exception as e:
            logger.error(f"创建内置工作流失败 {name}: {e}")

    return workflows
