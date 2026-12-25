@echo off
setlocal
cd /d "%~dp0"
call python.cmd app.py %*
