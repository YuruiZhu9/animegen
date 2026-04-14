#!/usr/bin/env python3
"""
animegen-v1 GPU 显存监控工具
实时监控 NVIDIA GPU 显存使用和温度，支持缓存清理
"""

import sys
import time
import argparse
from pathlib import Path
from typing import Optional, Dict, List

try:
    import pynvml
except ImportError:
    print("错误: 需要安装 pynvml")
    print("请运行: pip install pynvml")
    sys.exit(1)

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent


class VRAMMonitor:
    """GPU 显存监控器"""

    def __init__(self, warning_threshold: float = 0.9):
        """
        初始化监控器

        Args:
            warning_threshold: 显存警告阈值（0-1）
        """
        self.warning_threshold = warning_threshold
        self.available = False
        self.device_count = 0
        self._init_nvml()

    def _init_nvml(self):
        """初始化 NVML"""
        try:
            pynvml.nvmlInit()
            self.device_count = pynvml.nvmlDeviceGetCount()
            self.available = True
        except pynvml.NVMLError as e:
            print(f"警告: 无法初始化 NVML: {e}")
            print("请确保:")
            print("  1. 安装了 NVIDIA 驱动")
            print("  2. 安装了 CUDA 工具包")
            print("  3. GPU 可用")

    def get_gpu_info(self, device_index: int = 0) -> Optional[Dict]:
        """
        获取 GPU 信息

        Args:
            device_index: GPU 设备索引

        Returns:
            GPU 信息字典
        """
        if not self.available:
            return None

        if device_index >= self.device_count:
            return None

        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)

            # 获取显存信息
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)

            # 获取温度
            try:
                temperature = pynvml.nvmlDeviceGetTemperature(
                    handle, pynvml.NVML_TEMPERATURE_GPU
                )
            except pynvml.NVMLError:
                temperature = None

            # 获取 GPU 名称
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")

            # 获取利用率
            try:
                utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
                gpu_util = utilization.gpu
            except pynvml.NVMLError:
                gpu_util = None

            return {
                "index": device_index,
                "name": name,
                "memory": {
                    "total": mem_info.total,
                    "used": mem_info.used,
                    "free": mem_info.free,
                    "total_gb": mem_info.total / (1024**3),
                    "used_gb": mem_info.used / (1024**3),
                    "free_gb": mem_info.free / (1024**3),
                    "usage_percent": (mem_info.used / mem_info.total) * 100,
                },
                "temperature": temperature,
                "gpu_utilization": gpu_util,
            }

        except pynvml.NVMLError as e:
            print(f"错误: 无法获取 GPU 信息: {e}")
            return None

    def format_memory_bar(self, usage_percent: float, width: int = 30) -> str:
        """
        格式化显存使用进度条

        Args:
            usage_percent: 使用率百分比
            width: 进度条宽度

        Returns:
            进度条字符串
        """
        filled = int((usage_percent / 100) * width)
        bar = "█" * filled + "░" * (width - filled)

        # 根据使用率设置颜色
        if usage_percent >= self.warning_threshold * 100:
            color = "\033[91m"  # 红色
        elif usage_percent >= 70:
            color = "\033[93m"  # 黄色
        else:
            color = "\033[92m"  # 绿色

        return f"{color}[{bar}]\033[0m {usage_percent:5.1f}%"

    def display_info(self, info: Dict):
        """
        显示 GPU 信息

        Args:
            info: GPU 信息字典
        """
        mem = info["memory"]
        usage = mem["usage_percent"]

        print(f"\033[96m{'='*60}\033[0m")
        print(f"\033[96mGPU #{info['index']}: {info['name']}\033[0m")
        print(f"\033[96m{'='*60}\033[0m")

        # 显存信息
        print(f"\n显存:")
        print(f"  进度: {self.format_memory_bar(usage)}")
        print(f"  已用: {mem['used_gb']:.2f} GB / {mem['total_gb']:.2f} GB")
        print(f"  可用: {mem['free_gb']:.2f} GB")

        # 温度
        if info["temperature"] is not None:
            temp = info["temperature"]
            temp_color = "\033[91m" if temp >= 80 else "\033[93m" if temp >= 70 else ""
            print(f"\n温度: {temp_color}{temp}°C\033[0m")

        # GPU 利用率
        if info["gpu_utilization"] is not None:
            print(f"GPU 利用率: {info['gpu_utilization']}%")

        # 警告
        if usage >= self.warning_threshold * 100:
            print(f"\n\033[91m⚠ 警告: 显存使用率过高 ({usage:.1f}%)\033[0m")
            print(f"  建议:")
            print(f"    - 降低 batch_size")
            print(f"    - 降低生成分辨率")
            print(f"    - 使用 --cleanup 清理缓存")

        print()

    def cleanup_cache(self):
        """清理 GPU 缓存"""
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                print("✓ 已清理 PyTorch GPU 缓存")
                return True
            else:
                print("提示: PyTorch CUDA 不可用，跳过缓存清理")
                return False
        except ImportError:
            print("提示: 未安装 PyTorch，跳过缓存清理")
            return False

    def monitor_loop(
        self, interval: float = 2.0, device_index: int = 0, count: Optional[int] = None
    ):
        """
        监控循环

        Args:
            interval: 刷新间隔（秒）
            device_index: 监控的 GPU 索引
            count: 监控次数，None 表示无限循环
        """
        if not self.available:
            return

        iteration = 0
        try:
            while count is None or iteration < count:
                info = self.get_gpu_info(device_index)
                if info:
                    # 清屏（可选，为了更好的显示效果）
                    # os.system('cls' if os.name == 'nt' else 'clear')
                    self.display_info(info)

                if count is None:
                    time.sleep(interval)
                else:
                    iteration += 1
                    if iteration < count:
                        time.sleep(interval)

        except KeyboardInterrupt:
            print(f"\n监控已停止")

    def get_all_devices_info(self) -> List[Dict]:
        """获取所有 GPU 的信息"""
        if not self.available:
            return []

        infos = []
        for i in range(self.device_count):
            info = self.get_gpu_info(i)
            if info:
                infos.append(info)
        return infos


def cleanup_only():
    """仅执行缓存清理"""
    monitor = VRAMMonitor()
    if not monitor.available:
        return 1
    monitor.cleanup_cache()
    return 0


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(
        description="animegen-v1 GPU 显存监控工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python vram_monitor.py           # 默认监控，2秒刷新
  python vram_monitor.py -i 5      # 5秒刷新
  python vram_monitor.py -n 10     # 监控 10 次后退出
  python vram_monitor.py -d 1      # 监控 GPU #1
  python vram_monitor.py --cleanup # 清理 GPU 缓存后退出
        """,
    )

    parser.add_argument(
        "-i",
        "--interval",
        type=float,
        default=2.0,
        help="刷新间隔（秒），默认 2.0",
    )
    parser.add_argument(
        "-n",
        "--count",
        type=int,
        default=None,
        help="监控次数后退出，默认无限循环",
    )
    parser.add_argument(
        "-d",
        "--device",
        type=int,
        default=0,
        help="GPU 设备索引，默认 0",
    )
    parser.add_argument(
        "-w",
        "--warning",
        type=float,
        default=90.0,
        help="警告阈值（百分比），默认 90.0",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="清理 GPU 缓存后退出",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="列出所有 GPU 并退出",
    )

    args = parser.parse_args()

    monitor = VRAMMonitor(warning_threshold=args.warning / 100)

    if not monitor.available:
        return 1

    if args.cleanup:
        monitor.cleanup_cache()
        return 0

    if args.list:
        infos = monitor.get_all_devices_info()
        if not infos:
            print("未检测到 GPU 设备")
            return 1

        print(f"\n检测到 {len(infos)} 个 GPU 设备:\n")
        for info in infos:
            mem = info["memory"]
            print(f"GPU #{info['index']}: {info['name']}")
            print(f"  显存: {mem['total_gb']:.2f} GB")
            print(f"  当前使用: {mem['used_gb']:.2f} GB ({mem['usage_percent']:.1f}%)")
            if info["temperature"]:
                print(f"  温度: {info['temperature']}°C")
            print()
        return 0

    monitor.monitor_loop(
        interval=args.interval, device_index=args.device, count=args.count
    )
    return 0


# 支持作为模块导入
if __name__ == "__main__":
    sys.exit(main())
else:
    # 导出主要类和函数
    __all__ = ["VRAMMonitor", "cleanup_only"]
