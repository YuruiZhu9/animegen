#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工作流 API 路由
提供工作流的执行、管理和队列接口
"""

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional, List
from datetime import datetime

from ..workflow import (
    WorkflowEngine, Workflow, WorkflowContext, WorkflowResult,
    workflow_engine as global_engine,
)
from ..workflow.queue import (
    TaskQueue, QueuedTask, TaskStatus, TaskPriority,
    get_task_queue,
)
from ..workflow.parser import WorkflowParser, create_builtin_workflows
from ..workflow.nodes import NodeRegistry
from api.core.auth import get_current_api_key

router = APIRouter(prefix="/workflow", tags=["workflow"])
router.api_dependencies.append(Depends(get_current_api_key))


# ==================== 请求模型 ====================

class WorkflowExecuteRequest(BaseModel):
    """工作流执行请求"""
    workflow_id: str = Field(..., description="工作流 ID")
    parameters: Optional[Dict[str, Any]] = Field(default_factory=dict, description="参数覆盖")
    priority: Optional[str] = Field("normal", description="优先级: low, normal, high, urgent")
    async_mode: Optional[bool] = Field(False, description="是否异步执行")
    callback_url: Optional[str] = Field(None, description="完成回调 URL")


class WorkflowCreateRequest(BaseModel):
    """工作流创建请求"""
    workflow: Dict[str, Any] = Field(..., description="工作流定义")


class TaskCancelRequest(BaseModel):
    """任务取消请求"""
    task_id: str = Field(..., description="任务 ID")


# ==================== 响应模型 ====================

class WorkflowListResponse(BaseModel):
    """工作流列表响应"""
    workflows: List[Dict[str, Any]]


class WorkflowExecuteResponse(BaseModel):
    """工作流执行响应"""
    success: bool
    task_id: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class TaskInfoResponse(BaseModel):
    """任务信息响应"""
    task: Optional[Dict[str, Any]]


class TaskListResponse(BaseModel):
    """任务列表响应"""
    tasks: List[Dict[str, Any]]


class QueueStatsResponse(BaseModel):
    """队列统计响应"""
    stats: Dict[str, Any]


# ==================== 工作流管理 ====================

@router.get("/", response_model=WorkflowListResponse)
async def list_workflows():
    """
    列出所有已注册的工作流

    返回所有已加载的工作流定义
    """
    workflows = global_engine.list_workflows()
    return WorkflowListResponse(workflows=workflows)


@router.get("/{workflow_id}")
async def get_workflow(workflow_id: str):
    """
    获取指定工作流的详细信息

    - **workflow_id**: 工作流 ID
    """
    workflow = global_engine.get_workflow(workflow_id)
    if not workflow:
        raise HTTPException(status_code=404, detail=f"工作流不存在: {workflow_id}")

    return workflow.to_dict()


@router.post("/load")
async def load_workflows(background_tasks: BackgroundTasks):
    """
    重新加载所有工作流

    从 config/workflows/ 目录加载所有工作流定义
    """
    parser = WorkflowParser()

    # 清空现有工作流
    for wf_id in list(global_engine.workflows.keys()):
        global_engine.unregister_workflow(wf_id)

    # 加载内置工作流
    for workflow in create_builtin_workflows():
        global_engine.register_workflow(workflow)

    # 加载文件工作流
    workflows = parser.parse_directory("config/workflows")
    for workflow in workflows:
        global_engine.register_workflow(workflow)

    return {
        "message": f"已加载 {len(global_engine.workflows)} 个工作流",
        "workflows": [wf.config.id for wf in global_engine.workflows.values()],
    }


@router.post("/create")
async def create_workflow(request: WorkflowCreateRequest):
    """
    创建自定义工作流

    - **workflow**: 工作流定义（符合 DSL 格式的字典）
    """
    try:
        parser = WorkflowParser()
        workflow = parser.parse_dict(request.workflow)
        global_engine.register_workflow(workflow)

        return {
            "message": "工作流创建成功",
            "workflow_id": workflow.config.id,
            "workflow": workflow.to_dict(),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"创建工作流失败: {str(e)}")


# ==================== 工作流执行 ====================

@router.post("/execute", response_model=WorkflowExecuteResponse)
async def execute_workflow(
    request: WorkflowExecuteRequest,
    background_tasks: BackgroundTasks,
):
    """
    执行工作流

    - **workflow_id**: 工作流 ID
    - **parameters**: 参数覆盖（可选）
    - **priority**: 任务优先级：low, normal, high, urgent
    - **async_mode**: 是否异步执行（返回任务 ID）
    - **callback_url**: 完成回调 URL（异步模式）
    """
    # 检查工作流是否存在
    workflow = global_engine.get_workflow(request.workflow_id)
    if not workflow:
        raise HTTPException(status_code=404, detail=f"工作流不存在: {request.workflow_id}")

    # 创建上下文
    context = WorkflowContext()
    context.update(request.parameters)

    # 解析优先级
    priority_map = {
        "low": TaskPriority.LOW,
        "normal": TaskPriority.NORMAL,
        "high": TaskPriority.HIGH,
        "urgent": TaskPriority.URGENT,
    }
    priority = priority_map.get(request.priority, TaskPriority.NORMAL)

    # 异步执行
    if request.async_mode:
        queue = get_task_queue()
        task_id = queue.enqueue(
            workflow_id=request.workflow_id,
            context=context,
            overrides=request.parameters,
            priority=priority,
            callback_url=request.callback_url,
        )

        return WorkflowExecuteResponse(
            success=True,
            task_id=task_id,
        )

    # 同步执行
    result = await global_engine.execute(
        workflow_id=request.workflow_id,
        context=context,
        overrides=request.parameters,
    )

    return WorkflowExecuteResponse(
        success=result.success,
        result=result.to_dict() if result.success else None,
        error=result.error,
    )


# ==================== 任务队列管理 ====================

@router.get("/tasks/{task_id}", response_model=TaskInfoResponse)
async def get_task(task_id: str):
    """
    获取任务信息

    - **task_id**: 任务 ID
    """
    queue = get_task_queue()
    task = queue.get_task(task_id)

    if not task:
        raise HTTPException(status_code=404, detail=f"任务不存在: {task_id}")

    return TaskInfoResponse(task=task.to_dict())


@router.get("/tasks", response_model=TaskListResponse)
async def list_tasks(
    status: Optional[str] = None,
    limit: int = 50,
):
    """
    列出任务

    - **status**: 过滤状态：pending, running, completed, failed, cancelled
    - **limit**: 返回数量限制
    """
    queue = get_task_queue()

    task_status = None
    if status:
        try:
            task_status = TaskStatus(status)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"无效的状态: {status}")

    tasks = queue.list_tasks(status=task_status, limit=limit)
    return TaskListResponse(tasks=[t.to_dict() for t in tasks])


@router.post("/tasks/cancel")
async def cancel_task(request: TaskCancelRequest):
    """
    取消任务

    - **task_id**: 任务 ID
    """
    queue = get_task_queue()
    success = queue.cancel_task(request.task_id)

    if not success:
        raise HTTPException(status_code=404, detail=f"任务不存在或无法取消: {request.task_id}")

    return {"message": "任务已取消", "task_id": request.task_id}


@router.get("/queue/stats", response_model=QueueStatsResponse)
async def get_queue_stats():
    """
    获取队列统计信息
    """
    queue = get_task_queue()
    stats = queue.get_stats()
    return QueueStatsResponse(stats=stats)


# ==================== 节点类型 ====================

@router.get("/nodes")
async def list_node_types():
    """
    列出所有可用的节点类型
    """
    node_types = NodeRegistry.get_registered_types()
    return {
        "node_types": node_types,
        "count": len(node_types),
    }


# ==================== 初始化 ====================

async def init_workflows():
    """初始化工作流系统"""
    # 加载内置工作流
    for workflow in create_builtin_workflows():
        global_engine.register_workflow(workflow)

    # 加载文件工作流
    parser = WorkflowParser()
    workflows = parser.parse_directory("config/workflows")
    for workflow in workflows:
        global_engine.register_workflow(workflow)

    # 启动任务队列
    queue = get_task_queue()
    queue.start()

    return len(global_engine.workflows)
