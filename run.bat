@echo off
rem Starts Claude-Skyfall WITH a terminal window that shows the live timing HUD.
rem The desktop shortcut starts it without one (pythonw.exe skyfall.pyw).
rem Extra arguments are passed to main.py, for example: run.bat --debug-frames
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Claude-Skyfall is not installed yet - starting the installer.
    call "%~dp0install.bat"
    exit /b
)
title Claude-Skyfall
".venv\Scripts\python.exe" main.py %*
if errorlevel 1 pause
