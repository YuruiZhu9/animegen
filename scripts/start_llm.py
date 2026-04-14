#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM 启动脚本
启动 llama.cpp 服务器，提供 OpenAI 兼容的 API 接口
"""

import subprocess
import sys
import os
import time
import yaml
import signal
import requests
from pathlib import Path


class LLMServiceStarter:
    """LLM 服务启动器"""

    def __init__(self, config_path: str = None):
        """初始化启动器"""
        self.project_root = Path(__file__).parent.parent.absolute()
        self.config_path = config_path or self.project_root / "config" / "llm_config.yaml"
        self.config = self._load_config()
        self.server_process = None

    def _load_config(self):
        """加载配置文件"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            print(f"[错误] 配置文件不存在: {self.config_path}")
            sys.exit(1)
        except yaml.YAMLError as e:
            print(f"[错误] 配置文件格式错误: {e}")
            sys.exit(1)

    def check_executable(self) -> bool:
        """检查 llama.cpp 可执行文件是否存在"""
        exe_name = "llama-server.exe" if sys.platform == 'win32' else "llama-server"
        exe_path = self.project_root / self.config.get('llama_cpp', {}).get(
            'executable_path', f"llama-cpp/{exe_name}"
        )

        if not exe_path.exists():
            print(f"[错误] llama.cpp 可执行文件不存在: {exe_path}")
            print(f"  请确保 llama-cpp 目录下存在 {exe_name}")
            return False

        print(f"[OK] llama.cpp 可执行文件: {exe_path}")
        return True

    def check_model(self) -> bool:
        """检查模型文件是否存在"""
        model_path = self.project_root / self.config['model']['path']

        if not model_path.exists():
            print(f"[错误] 模型文件不存在: {model_path}")
            print(f"  请先下载模型文件")
            return False

        print(f"[OK] 模型文件: {model_path}")
        return True

    def check_vram(self) -> bool:
        """检查显存是否足够"""
        try:
            import psutil
            import GPUtil

            threshold = self.config['optimization']['low_vram_threshold']
            gpus = GPUtil.getGPUs()

            if not gpus:
                print("[警告] 未检测到 GPU，将使用 CPU 模式（速度较慢）")
                return True

            for gpu in gpus:
                used = gpu.memoryUsed
                total = gpu.memoryTotal
                usage_percent = (used / total) * 100

                print(f"[检测] GPU {gpu.id}: {gpu.name}")
                print(f"       显存使用: {used:.1f}MB / {total:.1f}MB ({usage_percent:.1f}%)")

                if usage_percent > threshold:
                    print(f"[警告] 显存使用率超过 {threshold}%，启动 LLM 可能导致性能问题")
                    return True  # 仍然允许启动，只是警告

            return True

        except ImportError:
            print("[提示] 未安装 GPUtil，跳过显存检测")
            return True
        except Exception as e:
            print(f"[警告] 显存检测失败: {e}")
            return True

    def wait_for_sd(self) -> bool:
        """等待 SD 服务启动"""
        delay = self.config['startup']['delay_after_sd']
        print(f"[等待] 等待 {delay} 秒后启动 LLM 服务...")
        time.sleep(delay)
        return True

    def build_server_command(self) -> list:
        """构建服务器启动命令"""
        exe_name = "llama-server.exe" if sys.platform == 'win32' else "llama-server"
        exe_path = self.project_root / self.config.get('llama_cpp', {}).get(
            'executable_path', f"llama-cpp/{exe_name}"
        )

        model_path = self.project_root / self.config['model']['path']

        cmd = [
            str(exe_path),
            "--model", str(model_path),
            "--host", self.config['server']['host'],
            "--port", str(self.config['server']['port']),
            "--n-gpu-layers", str(self.config['server']['n_gpu_layers']),
            "--n-ctx", str(self.config['server']['n_ctx']),
        ]

        # 添加额外参数
        additional_args = self.config.get('llama_cpp', {}).get('additional_args', [])
        cmd.extend(additional_args)

        return cmd

    def health_check(self) -> bool:
        """健康检查"""
        base_url = f"http://{self.config['server']['host']}:{self.config['server']['port']}"
        interval = self.config['startup']['health_check_interval']
        timeout = self.config['startup']['health_check_timeout']
        elapsed = 0

        print(f"[健康检查] 正在检查服务是否就绪...")

        while elapsed < timeout:
            try:
                response = requests.get(f"{base_url}/v1/models", timeout=2)
                if response.status_code == 200:
                    print(f"[OK] 服务已就绪: {base_url}")
                    print(f"[API] OpenAI 兼容接口: {base_url}/v1")
                    return True
            except requests.exceptions.RequestException:
                pass

            time.sleep(interval)
            elapsed += interval
            print(f"[等待] 服务启动中... ({elapsed}/{timeout}秒)", end='\r')

        print(f"\n[错误] 服务启动超时 ({timeout}秒)")
        return False

    def start(self):
        """启动 LLM 服务"""
        print("\n" + "=" * 60)
        print(" " * 15 + "LLM 服务启动器")
        print("=" * 60 + "\n")

        # 检查环境
        if not self.check_executable():
            return False

        if not self.check_model():
            return False

        if not self.check_vram():
            print("[警告] 显存不足，但仍尝试启动")

        # 等待 SD 服务
        if not self.wait_for_sd():
            return False

        # 构建启动命令
        cmd = self.build_server_command()
        print(f"\n[启动] 执行命令: {' '.join(cmd)}\n")

        # 设置信号处理
        def signal_handler(sig, frame):
            print("\n\n[停止] 正在停止 LLM 服务...")
            if self.server_process:
                self.server_process.terminate()
                try:
                    self.server_process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.server_process.kill()
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)
        if sys.platform != 'win32':
            signal.signal(signal.SIGTERM, signal_handler)

        # 启动服务器
        try:
            self.server_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding='utf-8',
                bufsize=1,
                universal_newlines=True
            )

            # 健康检查
            if self.health_check():
                print("\n[运行] 服务正在运行，按 Ctrl+C 停止")
                # 保持进程运行
                self.server_process.wait()
                return True
            else:
                self.server_process.terminate()
                return False

        except Exception as e:
            print(f"[错误] 启动失败: {e}")
            return False


def main():
    """主函数"""
    starter = LLMServiceStarter()
    success = starter.start()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
