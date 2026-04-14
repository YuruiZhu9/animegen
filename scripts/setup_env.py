#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
animegen 环境检测脚本
检测系统环境是否符合运行要求
"""

import subprocess
import sys
import os
import shutil
from pathlib import Path


def run_command(cmd):
    """执行命令并返回输出"""
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='ignore'
        )
        return result.stdout, result.stderr, result.returncode
    except Exception as e:
        return "", str(e), 1


def check_python_version():
    """检测 Python 版本（>= 3.10）"""
    version = sys.version_info
    major, minor = version.major, version.minor
    required = (3, 10)

    if (major, minor) >= required:
        return True, f"Python {major}.{minor}.{version.micro}", "✓ 通过"
    else:
        return False, f"Python {major}.{minor}.{version.micro}（需要 >= 3.10）", "✗ 不通过"


def check_cuda():
    """检测 CUDA 版本（>= 11.8）"""
    print("  检测 CUDA...")
    stdout, stderr, code = run_command("nvidia-smi")

    if code != 0:
        return False, "未安装 CUDA 或驱动", "✗ 不通过 - 请安装 NVIDIA 驱动"

    # 解析 nvidia-smi 输出获取 CUDA 版本
    for line in stdout.split('\n'):
        if 'CUDA Version:' in line:
            cuda_version = line.split('CUDA Version:')[1].strip().split()[0]
            try:
                major, minor = map(int, cuda_version.split('.')[:2])
                if (major, minor) >= (11, 8):
                    return True, f"CUDA {cuda_version}", "✓ 通过"
                else:
                    return False, f"CUDA {cuda_version}（需要 >= 11.8）", "✗ 不通过 - 请升级 CUDA"
            except:
                pass

    return True, "CUDA 已安装（版本未明确检测）", "⚠ 警告"


def check_gpu():
    """检测 GPU 型号和显存"""
    print("  检测 GPU...")
    stdout, stderr, code = run_command("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")

    if code != 0:
        return False, "无法检测 GPU", "✗ 不通过"

    gpus = []
    for line in stdout.strip().split('\n'):
        if line.strip():
            parts = line.split(',')
            if len(parts) >= 2:
                name = parts[0].strip()
                memory = parts[1].strip()
                gpus.append(f"{name} ({memory})")

    if not gpus:
        return False, "未检测到 GPU", "✗ 不通过"

    gpu_info = "; ".join(gpus)

    # 检查是否是 RTX 4060 8G
    is_4060 = any("4060" in gpu.upper() for gpu in gpus)
    if is_4060:
        return True, gpu_info, f"✓ 通过（检测到 RTX 4060）"
    else:
        return True, gpu_info, f"✓ 通过（GPU 可用）"


def check_disk_space(required_gb=20):
    """检测磁盘剩余空间"""
    print(f"  检测磁盘空间（需要 >= {required_gb}GB）...")
    try:
        # 获取当前驱动器
        if sys.platform == 'win32':
            current_drive = os.path.splitdrive(os.getcwd())[0] + '\\'
            free_bytes = shutil.disk_usage(current_drive).free
        else:
            free_bytes = shutil.disk_usage('/').free

        free_gb = free_bytes / (1024 ** 3)

        if free_gb >= required_gb:
            return True, f"{free_gb:.1f} GB 可用", "✓ 通过"
        else:
            return False, f"{free_gb:.1f} GB 可用（需要 >= {required_gb}GB）", "✗ 不通过"
    except Exception as e:
        return False, f"检测失败: {str(e)}", "⚠ 警告"


def check_memory(required_gb=16):
    """检测系统内存"""
    print(f"  检测系统内存（需要 >= {required_gb}GB）...")
    try:
        import psutil
        total_gb = psutil.virtual_memory().total / (1024 ** 3)

        if total_gb >= required_gb:
            return True, f"{total_gb:.1f} GB", "✓ 通过"
        else:
            return False, f"{total_gb:.1f} GB（需要 >= {required_gb}GB）", "✗ 不通过"
    except ImportError:
        return False, "psutil 未安装，无法检测", "⚠ 警告 - 运行 pip install psutil"
    except Exception as e:
        return False, f"检测失败: {str(e)}", "⚠ 警告"


def print_header():
    """打印标题"""
    print("\n" + "=" * 60)
    print(" " * 15 + "animegen 环境检测报告")
    print("=" * 60 + "\n")


def print_section(title):
    """打印章节标题"""
    print(f"\n【{title}】")


def print_check(name, value, status):
    """打印检测结果"""
    print(f"  {name:<20} : {value:<30} [{status}]")


def print_recommendations(failed_checks):
    """打印建议"""
    if failed_checks:
        print("\n" + "=" * 60)
        print("【修复建议】")
        print("=" * 60)
        for check, reason in failed_checks:
            print(f"  • {check}: {reason}")
    else:
        print("\n" + "=" * 60)
        print("【✓ 所有检测通过！环境已就绪】")
        print("=" * 60)


def main():
    """主函数"""
    print_header()

    all_passed = True
    failed_checks = []

    # 检测 Python 版本
    print_section("1. Python 环境")
    passed, info, status = check_python_version()
    print_check("Python 版本", info, status)
    if not passed:
        all_passed = False
        failed_checks.append(("Python 版本", "请升级 Python 到 3.10 或更高版本"))

    # 检测 CUDA
    print_section("2. CUDA 环境")
    cuda_passed, cuda_info, cuda_status = check_cuda()
    print_check("CUDA 版本", cuda_info, cuda_status)
    if not cuda_passed:
        all_passed = False
        failed_checks.append(("CUDA", "请安装 NVIDIA 驱动（CUDA >= 11.8）"))

    # 检测 GPU
    print_section("3. GPU 硬件")
    gpu_passed, gpu_info, gpu_status = check_gpu()
    print_check("GPU 型号", gpu_info, gpu_status)

    # 检测磁盘空间
    print_section("4. 磁盘空间")
    disk_passed, disk_info, disk_status = check_disk_space()
    print_check("磁盘空间", disk_info, disk_status)
    if not disk_passed:
        all_passed = False
        failed_checks.append(("磁盘空间", "请确保至少有 20GB 可用空间"))

    # 检测系统内存
    print_section("5. 系统内存")
    mem_passed, mem_info, mem_status = check_memory()
    print_check("系统内存", mem_info, mem_status)
    if not mem_passed:
        all_passed = False
        failed_checks.append(("系统内存", "建议至少 16GB 内存"))

    # 打印总结
    print()
    print("=" * 60)
    if all_passed:
        print("【✓ 环境检测全部通过】")
        print("  可以继续进行后续安装步骤。")
    else:
        print("【✗ 环境检测未完全通过】")
        print("  请根据上述建议修复问题后再继续。")
    print("=" * 60)

    print_recommendations(failed_checks)
    print()

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
