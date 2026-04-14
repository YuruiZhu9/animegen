#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Civitai 模型管理器
管理从 Civitai 下载的模型的安装、更新和卸载
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Callable
from datetime import datetime

from api.services.civitai_service import CivitaiService, ModelType


class CivitaiInstallInfo:
    """Civitai 模型安装信息"""

    def __init__(
        self,
        civitai_id: int,
        civitai_version_id: int,
        file_path: Path,
        model_type: ModelType,
        name: str,
        **kwargs
    ):
        self.civitai_id = civitai_id
        self.civitai_version_id = civitai_version_id
        self.file_path = file_path
        self.model_type = model_type
        self.name = name
        self.installed_at = kwargs.get("installed_at", datetime.now().isoformat())
        self.description = kwargs.get("description", "")
        self.tags = kwargs.get("tags", [])
        self.creator = kwargs.get("creator", "")
        self.base_model = kwargs.get("base_model", "")
        self.image_url = kwargs.get("image_url", "")
        self.file_size_mb = round(file_path.stat().st_size / (1024 * 1024), 2) if file_path.exists() else 0

    def to_dict(self) -> dict:
        return {
            "civitai_id": self.civitai_id,
            "civitai_version_id": self.civitai_version_id,
            "name": self.name,
            "model_type": self.model_type.value,
            "file_path": str(self.file_path),
            "file_size_mb": self.file_size_mb,
            "installed_at": self.installed_at,
            "description": self.description,
            "tags": self.tags,
            "creator": self.creator,
            "base_model": self.base_model,
            "image_url": self.image_url,
        }


class DownloadTask:
    """下载任务"""

    def __init__(
        self,
        task_id: str,
        model_id: int,
        version_id: int,
        destination: Path,
        filename: str
    ):
        self.task_id = task_id
        self.model_id = model_id
        self.version_id = version_id
        self.destination = destination
        self.filename = filename
        self.status = "pending"  # pending, downloading, completed, failed, cancelled
        self.progress = 0.0
        self.downloaded_bytes = 0
        self.total_bytes = 0
        self.error_message = ""
        self.started_at: Optional[datetime] = None
        self.completed_at: Optional[datetime] = None

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "model_id": self.model_id,
            "version_id": self.version_id,
            "status": self.status,
            "progress": round(self.progress, 2),
            "downloaded_bytes": self.downloaded_bytes,
            "total_bytes": self.total_bytes,
            "error_message": self.error_message,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
        }


class CivitaiManager:
    """
    Civitai 模型管理器

    功能:
    - search_and_download(): 搜索并下载模型
    - install_lora(): 安装 LoRA 模型
    - install_controlnet(): 安装 ControlNet 模型
    - get_installed_models(): 获取已安装模型列表
    - update_model(): 更新模型到最新版本
    """

    # 默认目录
    CIVITAI_DIR = Path("models/civitai")
    META_FILE = CIVITAI_DIR / "civitai_meta.json"

    def __init__(self, civitai_dir: Optional[Path] = None):
        """
        初始化 CivitaiManager

        Args:
            civitai_dir: Civitai 模型保存目录
        """
        self.civitai_dir = civitai_dir or self.CIVITAI_DIR
        self.civitai_dir.mkdir(parents=True, exist_ok=True)
        self._installed_models = self._load_installed_models()
        self._download_tasks: Dict[str, DownloadTask] = {}

    def _load_installed_models(self) -> Dict[str, CivitaiInstallInfo]:
        """加载已安装模型信息"""
        if not self.META_FILE.exists():
            return {}

        try:
            with open(self.META_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)

            models = {}
            for model_id, info in data.items():
                models[model_id] = CivitaiInstallInfo(
                    civitai_id=info["civitai_id"],
                    civitai_version_id=info["civitai_version_id"],
                    file_path=Path(info["file_path"]),
                    model_type=ModelType(info["model_type"]),
                    name=info["name"],
                    installed_at=info.get("installed_at"),
                    description=info.get("description", ""),
                    tags=info.get("tags", []),
                    creator=info.get("creator", ""),
                    base_model=info.get("base_model", ""),
                    image_url=info.get("image_url", ""),
                )
            return models
        except Exception as e:
            print(f"加载 Civitai 模型信息失败: {e}")
            return {}

    def _save_installed_models(self):
        """保存已安装模型信息"""
        data = {}
        for model_id, info in self._installed_models.items():
            data[model_id] = info.to_dict()

        self.META_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(self.META_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def search_and_download(
        self,
        query: str,
        model_type: Optional[ModelType] = None,
        limit: int = 10,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> List[Dict[str, Any]]:
        """
        搜索并下载模型

        Args:
            query: 搜索关键词
            model_type: 模型类型过滤
            limit: 搜索结果限制
            progress_callback: 进度回调函数

        Returns:
            下载的模型信息列表
        """
        # 搜索模型
        with CivitaiService() as service:
            models = service.search_simple(query, model_type, limit)

        # 下载第一个模型
        results = []
        for model in models[:1]:  # 默认只下载第一个
            if model.model_versions:
                latest_version = model.model_versions[0]
                task_id = f"download_{model.id}"

                download_task = DownloadTask(
                    task_id=task_id,
                    model_id=model.id,
                    version_id=latest_version.id,
                    destination=self.civitai_dir / model.type.value.lower(),
                    filename=latest_version.files[0].get("name", f"{model.name}.safetensors") if latest_version.files else f"{model.name}.safetensors"
                )

                self._download_tasks[task_id] = download_task

                # 执行下载
                try:
                    with CivitaiService() as service:
                        filepath = service.download_model(
                            model.id,
                            latest_version.id,
                            download_task.destination,
                            progress_callback,
                        )

                    if filepath:
                        # 记录安装信息
                        install_info = CivitaiInstallInfo(
                            civitai_id=model.id,
                            civitai_version_id=latest_version.id,
                            file_path=filepath,
                            model_type=model.type,
                            name=model.name,
                            description=model.description,
                            tags=model.tags,
                            creator=model.creator,
                            image_url=model.images[0].url if model.images else "",
                        )

                        key = f"{model.type.value}_{model.id}"
                        self._installed_models[key] = install_info
                        self._save_installed_models()

                        download_task.status = "completed"
                        download_task.completed_at = datetime.now()

                        results.append(install_info.to_dict())
                    else:
                        download_task.status = "failed"
                        download_task.error_message = "下载失败"

                except Exception as e:
                    download_task.status = "failed"
                    download_task.error_message = str(e)

        return results

    def install_lora(
        self,
        model_id: int,
        version_id: Optional[int] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        安装 LoRA 模型

        Args:
            model_id: Civitai 模型 ID
            version_id: 版本 ID（None 表示最新版本）
            progress_callback: 进度回调函数

        Returns:
            安装的模型信息
        """
        with CivitaiService() as service:
            model = service.get_model_info(model_id)
            if not model or model.type != ModelType.LORA:
                return None

            # 选择版本
            if version_id is None:
                versions = model.model_versions
                if not versions:
                    return None
                version = versions[0]
            else:
                version = next((v for v in model.model_versions if v.id == version_id), None)
                if not version:
                    return None

            # 下载
            destination = self.civitai_dir / "lora"
            filepath = service.download_model(
                model_id,
                version.id,
                destination,
                progress_callback,
            )

            if filepath:
                install_info = CivitaiInstallInfo(
                    civitai_id=model.id,
                    civitai_version_id=version.id,
                    file_path=filepath,
                    model_type=ModelType.LORA,
                    name=model.name,
                    description=model.description,
                    tags=model.tags,
                    creator=model.creator,
                    image_url=model.images[0].url if model.images else "",
                )

                key = f"lora_{model.id}"
                self._installed_models[key] = install_info
                self._save_installed_models()

                return install_info.to_dict()

        return None

    def install_controlnet(
        self,
        model_id: int,
        version_id: Optional[int] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        安装 ControlNet 模型

        Args:
            model_id: Civitai 模型 ID
            version_id: 版本 ID（None 表示最新版本）
            progress_callback: 进度回调函数

        Returns:
            安装的模型信息
        """
        with CivitaiService() as service:
            model = service.get_model_info(model_id)
            if not model or model.type != ModelType.CONTROLNET:
                return None

            # 选择版本
            if version_id is None:
                versions = model.model_versions
                if not versions:
                    return None
                version = versions[0]
            else:
                version = next((v for v in model.model_versions if v.id == version_id), None)
                if not version:
                    return None

            # 下载
            destination = self.civitai_dir / "controlnet"
            filepath = service.download_model(
                model_id,
                version.id,
                destination,
                progress_callback,
            )

            if filepath:
                install_info = CivitaiInstallInfo(
                    civitai_id=model.id,
                    civitai_version_id=version.id,
                    file_path=filepath,
                    model_type=ModelType.CONTROLNET,
                    name=model.name,
                    description=model.description,
                    tags=model.tags,
                    creator=model.creator,
                    image_url=model.images[0].url if model.images else "",
                )

                key = f"controlnet_{model.id}"
                self._installed_models[key] = install_info
                self._save_installed_models()

                return install_info.to_dict()

        return None

    def get_installed_models(self, model_type: Optional[ModelType] = None) -> List[Dict[str, Any]]:
        """
        获取已安装的 Civitai 模型列表

        Args:
            model_type: 模型类型过滤（None 表示全部）

        Returns:
            已安装模型信息列表
        """
        models = list(self._installed_models.values())

        if model_type:
            models = [m for m in models if m.model_type == model_type]

        return [m.to_dict() for m in models]

    def update_model(
        self,
        civitai_id: int,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        更新模型到最新版本

        Args:
            civitai_id: Civitai 模型 ID
            progress_callback: 进度回调函数

        Returns:
            更新后的模型信息
        """
        # 查找已安装的模型
        installed_key = None
        for key, info in self._installed_models.items():
            if info.civitai_id == civitai_id:
                installed_key = key
                break

        if not installed_key:
            return None

        # 获取最新版本
        with CivitaiService() as service:
            model = service.get_model_info(civitai_id)
            if not model or not model.model_versions:
                return None

            latest_version = model.model_versions[0]
            old_info = self._installed_models[installed_key]

            # 检查是否已是最新版本
            if old_info.civitai_version_id == latest_version.id:
                return old_info.to_dict()

            # 下载新版本
            destination = self.civitai_dir / model.type.value.lower()
            filepath = service.download_model(
                civitai_id,
                latest_version.id,
                destination,
                progress_callback,
            )

            if filepath:
                # 删除旧文件
                if old_info.file_path.exists():
                    old_info.file_path.unlink()

                # 更新安装信息
                new_info = CivitaiInstallInfo(
                    civitai_id=model.id,
                    civitai_version_id=latest_version.id,
                    file_path=filepath,
                    model_type=model.type,
                    name=model.name,
                    description=model.description,
                    tags=model.tags,
                    creator=model.creator,
                    image_url=model.images[0].url if model.images else "",
                )

                self._installed_models[installed_key] = new_info
                self._save_installed_models()

                return new_info.to_dict()

        return None

    def uninstall_model(self, civitai_id: int) -> bool:
        """
        卸载模型

        Args:
            civitai_id: Civitai 模型 ID

        Returns:
            是否成功卸载
        """
        # 查找已安装的模型
        installed_key = None
        for key, info in self._installed_models.items():
            if info.civitai_id == civitai_id:
                installed_key = key
                break

        if not installed_key:
            return False

        info = self._installed_models[installed_key]

        # 删除文件
        if info.file_path.exists():
            info.file_path.unlink()

        # 删除记录
        del self._installed_models[installed_key]
        self._save_installed_models()

        return True

    def get_download_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        """
        获取下载任务状态

        Args:
            task_id: 任务 ID

        Returns:
            任务状态信息
        """
        task = self._download_tasks.get(task_id)
        return task.to_dict() if task else None

    def cancel_download(self, task_id: str) -> bool:
        """
        取消下载任务

        Args:
            task_id: 任务 ID

        Returns:
            是否成功取消
        """
        task = self._download_tasks.get(task_id)
        if task and task.status in ["pending", "downloading"]:
            task.status = "cancelled"
            return True
        return False


# ============================================================================
# 便捷函数
# ============================================================================

def get_civitai_manager() -> CivitaiManager:
    """获取 CivitaiManager 实例"""
    return CivitaiManager()
