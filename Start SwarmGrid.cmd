@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m swarmgrid serve --open
) else (
    python -m swarmgrid serve --open
)
if errorlevel 1 pause
