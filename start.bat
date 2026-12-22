@echo off
setlocal
chcp 65001 >nul
title AIVlogVoice
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Missing .venv\Scripts\python.exe. See README.md for setup.
    goto failed
)
".venv\Scripts\python.exe" -m backend.launcher
if errorlevel 1 goto failed
popd
exit /b 0

:failed
popd
pause
exit /b 1
