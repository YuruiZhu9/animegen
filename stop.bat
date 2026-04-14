@echo off
chcp 65001 > nul

echo ============================================================
echo               animegen 停止服务脚本
echo ============================================================
echo.

echo 正在查找并停止相关进程...
echo.

REM 查找并停止 sd-webui 相关进程
echo [*] 检查 SD WebUI 进程...
for /f "tokens=2" %%i in ('tasklist ^| findstr /i "python.exe"') do (
    tasklist /fi "PID eq %%i" /v /fo csv | findstr /i "sd-webui" > nul
    if not errorlevel 1 (
        echo   [∗] 停止 SD WebUI 进程 (PID: %%i)
        taskkill /F /PID %%i > nul 2>&1
    )
)

REM 查找并停止 llama.cpp 相关进程
echo [*] 检查 LLaMA CPP 进程...
for /f "tokens=2" %%i in ('tasklist ^| findstr /i "python.exe"') do (
    tasklist /fi "PID eq %%i" /v /fo csv | findstr /i "llama" > nul
    if not errorlevel 1 (
        echo   [∗] 停止 LLaMA CPP 进程 (PID: %%i)
        taskkill /F /PID %%i > nul 2>&1
    )
)

REM 额外检查：停止所有可能的 main.py 或 webui.py 进程
echo [*] 检查其他相关进程...
taskkill /F /IM python.exe /FI "WINDOWTITLE eq sd-webui*" > nul 2>&1
taskkill /F /IM python.exe /FI "WINDOWTITLE eq llama*" > nul 2>&1

echo.
echo ============================================================
echo               所有服务已停止
echo ============================================================
echo.
timeout /t 2 > nul
