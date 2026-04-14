@echo off
chcp 65001 > nul
setlocal enabledelayedexpansion

echo ============================================================
echo               animegen 一键安装脚本
echo ============================================================
echo.

REM 检测 Python
echo [1/5] 检测 Python 环境...
python --version >nul 2>&1
if errorlevel 1 (
    echo   [x] 未检测到 Python
    echo.
    echo   请先安装 Python 3.10 或更高版本：
    echo   https://www.python.org/downloads/
    echo.
    pause
    exit /b 1
)

for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYTHON_VERSION=%%i
echo   [+] 检测到 Python %PYTHON_VERSION%
echo.

REM 检测 CUDA
echo [2/5] 检测 CUDA 环境...
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo   [!] 未检测到 NVIDIA 驱动
    set CUDA_VERSION=cpu
) else (
    for /f "tokens=2" %%i in ('nvidia-smi ^| findstr /i "CUDA Version"') do (
        set CUDA_LINE=%%i
    )
    for /f "tokens=3" %%i in ("!CUDA_LINE!") do set CUDA_VERSION=%%i
    echo   [+] 检测到 CUDA !CUDA_VERSION!
)
echo.

REM 创建虚拟环境
echo [3/5] 创建 Python 虚拟环境...
if exist venv (
    echo   [!] 虚拟环境已存在，跳过
) else (
    python -m venv venv
    if errorlevel 1 (
        echo   [x] 虚拟环境创建失败
        pause
        exit /b 1
    )
    echo   [+] 虚拟环境创建成功
)
echo.

REM 激活虚拟环境
call venv\Scripts\activate.bat

REM 安装依赖
echo [4/5] 安装项目依赖...
echo   [*] 升级 pip...
python -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple >nul

echo   [*] 安装 PyTorch...
if "%CUDA_VERSION%"=="cpu" (
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu -i https://pypi.tuna.tsinghua.edu.cn/simple
) else (
    pip install torch torchvision xformers -i https://pypi.tuna.tsinghua.edu.cn/simple
)

echo   [*] 安装项目依赖...
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
    echo   [x] 依赖安装失败
    pause
    exit /b 1
)
echo   [+] 依赖安装完成
echo.

REM 运行环境检测
echo [5/5] 运行环境检测...
python scripts/setup_env.py

echo.
echo ============================================================
echo               安装完成！
echo ============================================================
echo.
echo 使用方法：
echo   1. 激活虚拟环境: venv\Scripts\activate
echo   2. 运行启动脚本: start.bat
echo.
echo 如需停止所有服务，请运行: stop.bat
echo.
pause
