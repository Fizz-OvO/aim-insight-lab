@echo off
cd /d "%~dp0"
title AIM Insight Lab

:: Check administrator privileges and auto-elevate if needed
net session >nul 2>&1
if %errorlevel% neq 0 (
    echo Requesting administrator privileges for Raw Input capture...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

set "PY_CMD=python"
if exist "%LOCALAPPDATA%\Programs\Python\Python314\python.exe" (
    set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python314\python.exe"
)

echo Starting AIM Insight Lab (Administrator)...
"%PY_CMD%" "scripts\run_server.py"
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to start AIM Insight Lab.
    pause
)
