@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if defined ACA_PYTHON (
    set "RUNTIME=%ACA_PYTHON%"
) else if exist ".venv\Scripts\python.exe" (
    set "RUNTIME=.venv\Scripts\python.exe"
) else if exist "D:\tool\hunyuan3d\Hunyuan3D2_WinPortable\python_standalone\python.exe" (
    set "RUNTIME=D:\tool\hunyuan3d\Hunyuan3D2_WinPortable\python_standalone\python.exe"
) else (
    set "RUNTIME=python"
)
"%RUNTIME%" -B -m harness %*
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" if "%~1"=="" pause
exit /b %RESULT%
