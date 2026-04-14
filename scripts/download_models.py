#!/usr/bin/env python3
"""
animegen-v1 模型下载器
支持断点续传、进度显示、SHA256 校验
"""

import os
import sys
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# 延迟导入依赖，使 --list 功能可以在无依赖时工作
try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"


class ModelDownloader:
    """模型下载器 - 支持断点续传和校验"""

    def __init__(self, config_path: Optional[Path] = None):
        """
        初始化下载器

        Args:
            config_path: 模型配置文件路径，默认使用 config/models.yaml
        """
        if config_path is None:
            config_path = CONFIG_DIR / "models.yaml"

        self.config_path = Path(config_path)
        self.models = self._load_config()

    def _load_config(self) -> Dict:
        """加载模型配置"""
        if not self.config_path.exists():
            print(f"警告: 配置文件不存在 {self.config_path}")
            return self._get_default_config()

        if not HAS_YAML:
            print(f"警告: PyYAML 未安装，使用默认配置")
            return self._get_default_config()

        with open(self.config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f).get("models", {})

    def _get_default_config(self) -> Dict:
        """获取默认配置（占位符）"""
        return {
            "illustrious_sdxl": {
                "name": "Illustrious SDXL",
                "url": "https://huggingface.co/OnodaiOfIllustrious/illustrious-sdxl/resolve/main/illustrious-sdxl.safetensors",
                "sha256": None,  # 待填写
                "destination": "models/illustrious",
                "filename": "illustrious-sdxl.safetensors",
                "size_gb": 6.9,
            },
            "polycoder_int4": {
                "name": "PolyCoder 0.4B INT4",
                "url": "https://huggingface.co/polycoder-int4/model.gguf",  # 占位符
                "sha256": None,  # 待填写
                "destination": "models/poly",
                "filename": "polycoder-0.4b-int4.gguf",
                "size_gb": 0.3,
            },
        }

    def _calculate_sha256(self, filepath: Path, chunk_size: int = 8192) -> str:
        """计算文件 SHA256 校验和"""
        sha256 = hashlib.sha256()
        with open(filepath, "rb") as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                sha256.update(chunk)
        return sha256.hexdigest()

    def _get_download_size(self, url: str) -> Optional[int]:
        """获取文件总大小"""
        try:
            response = requests.head(url, timeout=10, allow_redirects=True)
            if response.status_code == 200:
                return int(response.headers.get("content-length", 0))
        except Exception as e:
            print(f"警告: 无法获取文件大小: {e}")
        return None

    def _download_file(
        self,
        url: str,
        filepath: Path,
        expected_sha256: Optional[str] = None,
        expected_size_gb: Optional[float] = None,
    ) -> bool:
        """
        下载文件，支持断点续传

        Args:
            url: 下载地址
            filepath: 保存路径
            expected_sha256: 期望的 SHA256 校验和
            expected_size_gb: 期望的文件大小（GB）

        Returns:
            bool: 下载是否成功
        """
        if not HAS_REQUESTS:
            print(f"错误: 需要安装 requests 模块")
            return False

        filepath.parent.mkdir(parents=True, exist_ok=True)

        # 检查是否已存在且完整
        if filepath.exists():
            if expected_sha256:
                print(f"校验已有文件: {filepath.name}")
                actual_sha256 = self._calculate_sha256(filepath)
                if actual_sha256.lower() == expected_sha256.lower():
                    print(f"✓ 文件已存在且校验通过，跳过下载")
                    return True
                else:
                    print(f"✗ 文件校验失败，重新下载")
                    filepath.unlink()
            else:
                print(f"✓ 文件已存在: {filepath.name}")
                return True

        # 获取文件总大小
        total_size = self._get_download_size(url)
        if total_size:
            size_gb = total_size / (1024**3)
            print(f"文件大小: {size_gb:.2f} GB")
        elif expected_size_gb:
            print(f"预计大小: {expected_size_gb:.2f} GB")

        # 检查临时文件（断点续传）
        temp_filepath = filepath.with_suffix(filepath.suffix + ".tmp")
        initial_pos = 0

        if temp_filepath.exists():
            initial_pos = temp_filepath.stat().st_size
            print(f"发现未完成的下载，从 {(initial_pos / 1024**2):.1f} MB 处继续")

        headers = {}
        if initial_pos > 0:
            headers["Range"] = f"bytes={initial_pos}-"

        try:
            with requests.get(
                url, stream=True, headers=headers, timeout=30
            ) as response:
                response.raise_for_status()

                mode = "ab" if initial_pos > 0 else "wb"

                with open(temp_filepath, mode) as f:
                    if HAS_TQDM:
                        progress_bar = tqdm(
                            total=total_size,
                            initial=initial_pos,
                            unit="B",
                            unit_scale=True,
                            unit_divisor=1024,
                            desc=filepath.name,
                        )
                    else:
                        progress_bar = None
                        print(f"下载中... (预计 {expected_size_gb or '?'} GB)")

                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            if progress_bar:
                                progress_bar.update(len(chunk))

                    if progress_bar:
                        progress_bar.close()

            # 下载完成，重命名文件
            temp_filepath.rename(filepath)

            # SHA256 校验
            if expected_sha256:
                print(f"校验文件: {filepath.name}")
                actual_sha256 = self._calculate_sha256(filepath)
                if actual_sha256.lower() != expected_sha256.lower():
                    print(f"✗ SHA256 校验失败!")
                    print(f"  期望: {expected_sha256}")
                    print(f"  实际: {actual_sha256}")
                    filepath.unlink()
                    return False
                print(f"✓ SHA256 校验通过")

            print(f"✓ 下载完成: {filepath}")
            return True

        except requests.exceptions.RequestException as e:
            print(f"✗ 下载失败: {e}")
            return False
        except Exception as e:
            print(f"✗ 保存文件失败: {e}")
            if temp_filepath.exists():
                print(f"临时文件保留在: {temp_filepath}")
            return False

    def download_model(self, model_id: str) -> bool:
        """下载单个模型"""
        if not HAS_REQUESTS:
            print(f"错误: 需要安装 requests 模块")
            print(f"请运行: pip install requests")
            return False

        if model_id not in self.models:
            print(f"错误: 未找到模型配置 '{model_id}'")
            return False

        config = self.models[model_id]
        name = config.get("name", model_id)
        url = config.get("url")
        sha256 = config.get("sha256")
        size_gb = config.get("size_gb")
        destination = PROJECT_ROOT / config.get("destination", "models")
        filename = config.get("filename", model_id)

        print(f"\n{'='*60}")
        print(f"下载模型: {name}")
        print(f"{'='*60}")
        print(f"URL: {url}")
        print(f"目标: {destination / filename}")

        if not url:
            print(f"错误: 未配置下载 URL")
            return False

        filepath = destination / filename
        return self._download_file(url, filepath, sha256, size_gb)

    def download_all(self) -> Dict[str, bool]:
        """下载所有配置的模型"""
        results = {}
        for model_id in self.models:
            results[model_id] = self.download_model(model_id)
        return results

    def list_models(self):
        """列出所有配置的模型"""
        print(f"\n{'='*60}")
        print(f"可用模型列表")
        print(f"{'='*60}")

        for model_id, config in self.models.items():
            name = config.get("name", model_id)
            size_gb = config.get("size_gb", "未知")
            destination = config.get("destination", "models")
            filename = config.get("filename", model_id)
            filepath = PROJECT_ROOT / destination / filename

            # 使用 ASCII 兼容的状态符号
            status = "[OK] 已下载" if filepath.exists() else "[--] 未下载"

            print(f"\n[{model_id}] {name}")
            print(f"  文件: {filename}")
            print(f"  大小: {size_gb} GB")
            print(f"  状态: {status}")


def main():
    """命令行入口"""
    import argparse

    parser = argparse.ArgumentParser(description="animegen-v1 模型下载器")
    parser.add_argument(
        "model",
        nargs="?",
        help="模型 ID（留空则下载所有模型）",
    )
    parser.add_argument(
        "-l", "--list",
        action="store_true",
        help="列出所有可用模型",
    )
    parser.add_argument(
        "-c", "--config",
        type=Path,
        default=CONFIG_DIR / "models.yaml",
        help="模型配置文件路径",
    )

    args = parser.parse_args()

    downloader = ModelDownloader(config_path=args.config)

    if args.list:
        downloader.list_models()
        return 0

    if args.model:
        success = downloader.download_model(args.model)
        return 0 if success else 1
    else:
        results = downloader.download_all()
        total = len(results)
        success_count = sum(1 for v in results.values() if v)

        print(f"\n{'='*60}")
        print(f"下载完成: {success_count}/{total} 个模型")
        print(f"{'='*60}")

        return 0 if success_count == total else 1


if __name__ == "__main__":
    sys.exit(main())
