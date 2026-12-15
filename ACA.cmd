@echo off
cd /d "%~dp0"
set "PY=D:\tool\hunyuan3d\Hunyuan3D2_WinPortable\python_standalone\pythonw.exe"
if exist "%PY%" (
    start "" "%PY%" -B desktop.py
) else (
    python -B desktop.py
    if errorlevel 1 pause
)
