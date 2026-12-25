@echo off
setlocal
set "PROJECT_ROOT=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "YOLO_CONFIG_DIR=%PROJECT_ROOT%config"
set "PATH=%PROJECT_ROOT%.venv\Scripts;%PATH%"
"%PROJECT_ROOT%.venv\Scripts\python.exe" %*
