@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "OMP_NUM_THREADS=2"
set "MKL_NUM_THREADS=2"
if defined ACA_MOBILE_PYTHON (
    set "RUNTIME=%ACA_MOBILE_PYTHON%"
) else if exist "%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe" (
    set "RUNTIME=%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe"
) else (
    set "RUNTIME=python"
)
"%RUNTIME%" -B -m mobile %*
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" if "%~1"=="" pause
exit /b %RESULT%
