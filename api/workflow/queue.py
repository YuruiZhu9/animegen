#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工作流队列管理
提供异步任务队列，支持工作流的排队和后台执行
"""

import asyncio
import logging
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import uuid

from .workflow import Workflow, WorkflowContext, WorkflowResult, WorkflowEngine

logger = logging.getLogger(__name__)


class TaskStatus(str, Enum):
    """任务状态"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskPriority(int, Enum):
    """任务优先级"""
    LOW = 0
    NORMAL = 1
    HIGH = 2
    URGENT = 3


@dataclass
class QueuedTask:
    """
    队列任务
    """
    id: str
    workflow_id: str
    context: WorkflowContext
    overrides: Dict[str, Any] = field(default_factory=dict)
    status: TaskStatus = TaskStatus.PENDING
    priority: TaskPriority = TaskPriority.NORMAL
    created_at: datetime = field(default_factory=datetime.utcnow)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    result: Optional[WorkflowResult] = None
    error: Optional[str] = None
    callback_url: Optional[str] = None  # 完成后的回调 URL
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "id": self.id,
            "workflow_id": self.workflow_id,
            "status": self.status.value,
            "priority": self.priority.value,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "result": self.result.to_dict() if self.result else None,
            "error": self.error,
            "callback_url": self.callback_url,
            "metadata": self.metadata,
        }


class TaskQueue:
    """
    任务队列
    管理工作流任务的排队和执行
    """

    def __init__(
        self,
        workflow_engine: WorkflowEngine,
        max_concurrent_tasks: int = 2,
        check_interval: float = 0.5,
    ):
        self.workflow_engine = workflow_engine
        self.max_concurrent_tasks = max_concurrent_tasks
        self.check_interval = check_interval

        self._queue: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self._tasks: Dict[str, QueuedTask] = {}
        self._running_tasks: Dict[str, asyncio.Task] = {}
        self._worker_task: Optional[asyncio.Task] = None
        self._is_running = False

        # 回调处理器
        self._callback_handlers: Dict[str, Callable] = {}

    def start(self):
        """启动队列处理器"""
        if self._is_running:
            return

        self._is_running = True
        self._worker_task = asyncio.create_task(self._worker())
        logger.info("任务队列已启动")

    async def stop(self):
        """停止队列处理器"""
        if not self._is_running:
            return

        self._is_running = False

        # 取消所有运行中的任务
        for task in self._running_tasks.values():
            task.cancel()

        # 等待 worker 完成
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass

        logger.info("任务队列已停止")

    def enqueue(
        self,
        workflow_id: str,
        context: WorkflowContext,
        overrides: Optional[Dict[str, Any]] = None,
        priority: TaskPriority = TaskPriority.NORMAL,
        callback_url: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        将任务加入队列

        Args:
            workflow_id: 工作流 ID
            context: 工作流上下文
            overrides: 参数覆盖
            priority: 任务优先级
            callback_url: 完成回调 URL
            metadata: 额外元数据

        Returns:
            任务 ID
        """
        task_id = str(uuid.uuid4())

        task = QueuedTask(
            id=task_id,
            workflow_id=workflow_id,
            context=context,
            overrides=overrides or {},
            priority=priority,
            callback_url=callback_url,
            metadata=metadata or {},
        )

        self._tasks[task_id] = task
        # 使用负优先级，使高优先级任务先出队
        self._queue.put_nowait((-priority.value, task.created_at.timestamp(), task_id))

        logger.info(f"任务已加入队列: {task_id} (工作流: {workflow_id}, 优先级: {priority.name})")
        return task_id

    def get_task(self, task_id: str) -> Optional[QueuedTask]:
        """获取任务信息"""
        return self._tasks.get(task_id)

    def cancel_task(self, task_id: str) -> bool:
        """取消任务"""
        task = self._tasks.get(task_id)
        if not task:
            return False

        if task.status == TaskStatus.RUNNING:
            # 取消运行中的任务
            running_task = self._running_tasks.get(task_id)
            if running_task:
                running_task.cancel()
        elif task.status == TaskStatus.PENDING:
            # 从队列中移除（标记为已取消）
            task.status = TaskStatus.CANCELLED
            return True

        return False

    def list_tasks(
        self,
        status: Optional[TaskStatus] = None,
        limit: int = 50,
    ) -> List[QueuedTask]:
        """列出任务"""
        tasks = list(self._tasks.values())

        if status:
            tasks = [t for t in tasks if t.status == status]

        # 按创建时间倒序
        tasks.sort(key=lambda t: t.created_at, reverse=True)

        return tasks[:limit]

    async def _worker(self):
        """队列处理工作协程"""
        logger.info("队列处理器启动")

        while self._is_running:
            try:
                # 检查是否可以启动新任务
                if len(self._running_tasks) >= self.max_concurrent_tasks:
                    await asyncio.sleep(self.check_interval)
                    continue

                # 获取下一个任务
                try:
                    priority, created_at, task_id = await asyncio.wait_for(
                        self._queue.get(),
                        timeout=self.check_interval
                    )
                except asyncio.TimeoutError:
                    continue

                task = self._tasks.get(task_id)
                if not task:
                    continue

                # 检查任务是否已被取消
                if task.status == TaskStatus.CANCELLED:
                    continue

                # 启动任务执行
                execution_task = asyncio.create_task(self._execute_task(task))
                self._running_tasks[task_id] = execution_task

                # 任务完成后清理
                execution_task.add_done_callback(
                    lambda t, tid=task_id: self._running_tasks.pop(tid, None)
                )

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"队列处理器异常: {e}", exc_info=True)

        logger.info("队列处理器停止")

    async def _execute_task(self, task: QueuedTask):
        """执行单个任务"""
        task.status = TaskStatus.RUNNING
        task.started_at = datetime.utcnow()

        logger.info(f"开始执行任务: {task.id} (工作流: {task.workflow_id})")

        try:
            result = await self.workflow_engine.execute(
                workflow_id=task.workflow_id,
                context=task.context,
                overrides=task.overrides,
            )

            task.result = result
            task.status = TaskStatus.COMPLETED if result.success else TaskStatus.FAILED
            task.error = result.error

            logger.info(
                f"任务执行完成: {task.id} "
                f"(状态: {task.status.value}, 耗时: {result.execution_time_ms}ms)"
            )

        except asyncio.CancelledError:
            task.status = TaskStatus.CANCELLED
            task.error = "任务已被取消"
            logger.info(f"任务已取消: {task.id}")

        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error = str(e)
            logger.error(f"任务执行异常: {task.id} - {e}", exc_info=True)

        finally:
            task.completed_at = datetime.utcnow()

            # 执行回调
            if task.callback_url:
                await self._send_callback(task)

            # 执行注册的回调处理器
            for handler_name, handler in self._callback_handlers.items():
                try:
                    await handler(task)
                except Exception as e:
                    logger.error(f"回调处理器 {handler_name} 执行失败: {e}")

    async def _send_callback(self, task: QueuedTask):
        """发送回调通知"""
        if not task.callback_url:
            return

        try:
            import httpx
            async with httpx.AsyncClient() as client:
                await client.post(
                    task.callback_url,
                    json=task.to_dict(),
                    timeout=10.0,
                )
                logger.debug(f"回调已发送: {task.callback_url}")
        except Exception as e:
            logger.error(f"发送回调失败: {e}")

    def register_callback_handler(self, name: str, handler: Callable):
        """注册回调处理器"""
        self._callback_handlers[name] = handler

    def unregister_callback_handler(self, name: str):
        """注销回调处理器"""
        self._callback_handlers.pop(name, None)

    def get_stats(self) -> Dict[str, Any]:
        """获取队列统计信息"""
        total_tasks = len(self._tasks)
        pending = sum(1 for t in self._tasks.values() if t.status == TaskStatus.PENDING)
        running = sum(1 for t in self._tasks.values() if t.status == TaskStatus.RUNNING)
        completed = sum(1 for t in self._tasks.values() if t.status == TaskStatus.COMPLETED)
        failed = sum(1 for t in self._tasks.values() if t.status == TaskStatus.FAILED)

        return {
            "queue_size": self._queue.qsize(),
            "running_tasks": len(self._running_tasks),
            "max_concurrent_tasks": self.max_concurrent_tasks,
            "total_tasks": total_tasks,
            "pending": pending,
            "running": running,
            "completed": completed,
            "failed": failed,
        }


# 全局任务队列实例
task_queue = None


def get_task_queue() -> TaskQueue:
    """获取全局任务队列实例"""
    global task_queue
    if task_queue is None:
        from .workflow import workflow_engine
        task_queue = TaskQueue(workflow_engine)
    return task_queue
