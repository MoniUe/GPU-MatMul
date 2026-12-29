@echo off
setlocal
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "PY=python"
if defined VIRTUAL_ENV set "PY=%VIRTUAL_ENV%\Scripts\python.exe"
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
"%PY%" -c "import tkinter,numpy,pyopencl,psutil" 2>nul
if errorlevel 1 (
  set "PY=%USERPROFILE%\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
)
"%PY%" -c "import tkinter,numpy,pyopencl,psutil" 2>nul
if errorlevel 1 (
  echo 请安装含 Tk 的 Python，并在项目目录执行 python -m pip install -r requirements.txt
  pause
  exit /b 1
)
"%PY%" "%~dp0gpu_bench_gui.py"
if errorlevel 1 pause
