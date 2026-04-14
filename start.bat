@echo off
REM animegen 一键启动脚本
chcp 65001 >nul
setlocal enabledelayedexpansion

REM 项目根目录
set PROJECT_ROOT=%~dp0
cd /d "%PROJECT_ROOT%"

REM 颜色定义
set "GREEN=[92m"
set "YELLOW=[93m"
set "RED=[91m"
set "CYAN=[96m"
set "RESET=[0m"

cls
echo.
echo %CYAN%════════════════════════════════════════════════════════════════%RESET%
echo %CYAN%  AnimeGen RTX4060 AI 二次元制图工作站%CYAN%                        %RESET%
echo %CYAN%  一键启动脚本 v1.4%CYAN%                                            %RESET%
echo %CYAN%════════════════════════════════════════════════════════════════%RESET%
echo.

REM 检查虚拟环境
set VENV_PATH=%PROJECT_ROOT%venv
if not exist "%VENV_PATH%\Scripts\activate.bat" (
    echo %YELLOW%[WARNING]%RESET% Python 虚拟环境不存在
    echo 请先运行: install.bat
    pause
    exit /b 1
)

echo %GREEN%[1/6]%RESET% 激活 Python 虚拟环境...
call "%VENV_PATH%\Scripts\activate.bat"

echo.
echo %GREEN%[2/6]%RESET% 环境检测...
python scripts/setup_env.py
if errorlevel 1 (
    echo %RED%[ERROR]%RESET% 环境检测失败
    pause
    exit /b 1
)

echo.
echo %GREEN%[3/6]%RESET% 启动 FastAPI 服务 (端口 8888)...
start "animegen-API" cmd /k "python scripts/start_api.py"

echo   FastAPI: http://localhost:8888
echo   API文档: http://localhost:8888/docs
echo.

echo %GREEN%[4/6]%RESET% 启动 SD WebUI (端口 7860)...
start "animegen-SD" cmd /k "python scripts/start_sd.py"
echo   SD WebUI: http://localhost:7860
echo.

echo %GREEN%[5/6]%RESET% 启动 LLM 服务 (端口 8080)...
start "animegen-LLM" cmd /k "python scripts/start_llm.py"
echo   LLM API: http://localhost:8080
echo.

echo %GREEN%[6/6]%RESET% 启动显存监控...
start "animegen-VRAM" cmd /k "python scripts/vram_monitor.py"

echo.
echo %CYAN%════════════════════════════════════════════════════════════════%RESET%
echo %GREEN%所有服务已启动！%RESET%
echo.
echo   FastAPI:  http://localhost:8888
echo   SD WebUI: http://localhost:7860
echo   LLM API:  http://localhost:8080
echo.
echo %YELLOW%提示:%RESET% 首次启动可能需要较长时间加载模型
echo 按 Ctrl+C 可停止 API 服务（其他窗口需手动关闭）
echo %CYAN%════════════════════════════════════════════════════════════════%RESET%
echo.

REM 等待 API 服务退出（前台运行）
python scripts/start_api.py
