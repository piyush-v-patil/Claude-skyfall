@echo off
rem Starts Claude-Skyfall from its virtual environment. Extra arguments are passed to main.py.
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Claude-Skyfall is not installed yet - starting the installer.
    call "%~dp0install.bat"
    exit /b
)
set "SKYFALL_ARGS="
if exist ".venv\skyfall_args.txt" set /p SKYFALL_ARGS=<".venv\skyfall_args.txt"
title Claude-Skyfall
".venv\Scripts\python.exe" main.py %SKYFALL_ARGS% %*
if errorlevel 1 pause
