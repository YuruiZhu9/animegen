#!/usr/bin/env python3
"""
animegen-v1 SD WebUI 启动脚本
针对 RTX 4060 8GB 优化，自动检测模型并启动服务
"""

import os
import sys
import time
import signal
import subprocess
import requests
import yaml
from pathlib import Path
from typing import Optional

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"


class SDWebUIStarter:
    """SD WebUI 启动器"""

    def __init__(self):
        self.process: Optional[subprocess.Popen] = None
        self.config = self._load_config()
        self.shutdown_requested = False

        # 注册信号处理
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _load_config(self) -> dict:
        """加载 SD 配置"""
        config_path = CONFIG_DIR / "sd_config.yaml"
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        return self._get_default_config()

    def _get_default_config(self) -> dict:
        """获取默认配置"""
        return {
            "api": {"port": 7860, "host": "127.0.0.1"},
            "model": {
                "checkpoint_dir": "models/illustrious",
                "default_checkpoint": "illustrious-sdxl.safetensors",
            },
            "memory": {
                "medvram_sdxl": True,
                "xformers": True,
                "batch_size": 1,
            },
            "output": {"directory": "outputs"},
        }

    def _signal_handler(self, signum, frame):
        """处理退出信号"""
        print(f"\n收到退出信号，正在优雅关闭...")
        self.shutdown_requested = True
        self.stop()

    def _check_model(self) -> bool:
        """检查模型文件是否存在"""
        model_dir = PROJECT_ROOT / self.config["model"]["checkpoint_dir"]
        model_name = self.config["model"]["default_checkpoint"]
        model_path = model_dir / model_name

        print(f"检查模型文件: {model_path}")

        if model_path.exists():
            print(f"✓ 模型文件存在")
            return True

        print(f"✗ 模型文件不存在")
        print(f"\n请先运行模型下载器:")
        print(f"  python scripts/download_models.py")
        return False

    def _health_check(self, host: str, port: int, timeout: int = 120) -> bool:
        """
        健康检查 - 轮询 API 端点

        Args:
            host: API 主机地址
            port: API 端口
            timeout: 超时时间（秒）

        Returns:
            bool: 服务是否就绪
        """
        api_url = f"http://{host}:{port}/sdapi/v1/sd-models"

        print(f"等待服务启动...")
        print(f"健康检查端点: {api_url}")

        start_time = time.time()
        check_interval = 2

        while time.time() - start_time < timeout:
            if self.shutdown_requested:
                return False

            try:
                response = requests.get(api_url, timeout=5)
                if response.status_code == 200:
                    print(f"✓ SD WebUI API 已就绪")
                    return True
            except requests.exceptions.RequestException:
                pass

            elapsed = int(time.time() - start_time)
            print(f"  等待中... {elapsed}s", end="\r")
            time.sleep(check_interval)

        print(f"\n✗ 启动超时 ({timeout}s)")
        return False

    def _find_webui_path(self) -> Optional[Path]:
        """查找 SD WebUI 安装路径"""
        # 常见的安装路径
        possible_paths = [
            PROJECT_ROOT / "sd-webui",
            PROJECT_ROOT / "stable-diffusion-webui",
            PROJECT_ROOT / "webui",
        ]

        for path in possible_paths:
            if path.exists():
                webui_py = path / "webui.py"
                if webui_py.exists():
                    return path

        return None

    def _build_launch_args(self, webui_path: Path) -> list:
        """构建启动命令参数"""
        api_config = self.config.get("api", {})
        memory_config = self.config.get("memory", {})
        model_config = self.config.get("model", {})
        output_config = self.config.get("output", {})

        args = [
            sys.executable,
            str(webui_path / "webui.py"),
            # API 配置
            "--api",
            f"--port={api_config.get('port', 7860)}",
            f"--listen={api_config.get('host', '127.0.0.1')}",
            # 显存优化
            "--medvram-sdxl" if memory_config.get("medvram_sdxl") else "--medvram",
            "--xformers" if memory_config.get("xformers") else "",
            # 模型路径
            f"--ckpt-dir={PROJECT_ROOT / model_config['checkpoint_dir']}",
            # 输出目录
            f"--outdir={PROJECT_ROOT / output_config.get('directory', 'outputs')}",
            # 其他优化
            "--no-half-vae",
            "--skip-python-version-check",
            "--skip-torch-cuda-test",
            "--skip-install",
        ]

        # 过滤空参数
        args = [arg for arg in args if arg]

        return args

    def start(self) -> bool:
        """启动 SD WebUI"""
        print(f"{'='*60}")
        print(f"animegen-v1 SD WebUI 启动器")
        print(f"{'='*60}")

        # 检查模型
        if not self._check_model():
            return False

        # 查找 WebUI
        webui_path = self._find_webui_path()
        if not webui_path:
            print(f"✗ 未找到 SD WebUI 安装目录")
            print(f"\n请将 AUTOMATIC1111 Stable Diffusion WebUI 安装到以下位置之一:")
            print(f"  - {PROJECT_ROOT / 'sd-webui'}")
            print(f"  - {PROJECT_ROOT / 'stable-diffusion-webui'}")
            print(f"\n或运行安装脚本: install.bat")
            return False

        print(f"✓ 找到 SD WebUI: {webui_path}")

        # 构建启动命令
        args = self._build_launch_args(webui_path)
        print(f"\n启动参数:")
        for arg in args[2:]:  # 跳过 python 和路径
            print(f"  {arg}")

        # 启动进程
        print(f"\n启动 SD WebUI...")
        try:
            self.process = subprocess.Popen(
                args,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True,
            )
        except Exception as e:
            print(f"✗ 启动失败: {e}")
            return False

        # 健康检查
        api_config = self.config.get("api", {})
        host = api_config.get("host", "127.0.0.1")
        port = api_config.get("port", 7860)

        if not self._health_check(host, port):
            self.stop()
            return False

        # 输出访问信息
        print(f"\n{'='*60}")
        print(f"✓ SD WebUI 已启动")
        print(f"{'='*60}")
        print(f"Web UI: http://{host}:{port}")
        print(f"API: http://{host}:{port}/sdapi/v1/")
        print(f"\n按 Ctrl+C 停止服务")

        return True

    def stop(self):
        """停止 SD WebUI"""
        if self.process:
            print(f"\n正在停止 SD WebUI...")
            self.process.terminate()

            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                print(f"强制终止进程...")
                self.process.kill()

            print(f"✓ SD WebUI 已停止")
            self.process = None

    def wait(self):
        """等待进程结束"""
        if self.process:
            try:
                self.process.wait()
            except KeyboardInterrupt:
                pass

    def run(self) -> int:
        """运行启动器（主入口）"""
        if not self.start():
            return 1

        self.wait()
        return 0


def main():
    """命令行入口"""
    import argparse

    parser = argparse.ArgumentParser(description="animegen-v1 SD WebUI 启动器")
    parser.add_argument(
        "--no-check",
        action="store_true",
        help="跳过模型检查",
    )
    parser.add_argument(
        "--port",
        type=int,
        help="覆盖 API 端口",
    )

    args = parser.parse_args()

    starter = SDWebUIStarter()

    # 应用命令行覆盖
    if args.port:
        starter.config["api"]["port"] = args.port

    if args.no_check:
        print(f"警告: 跳过模型检查")

    return starter.run()


if __name__ == "__main__":
    sys.exit(main())
