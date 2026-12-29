@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
if exist "%USERPROFILE%\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\pythonw.exe" (
  start "" "%USERPROFILE%\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\pythonw.exe" "%~dp0gpu_bench_gui.py"
) else (
  start "" pythonw "%~dp0gpu_bench_gui.py"
)
