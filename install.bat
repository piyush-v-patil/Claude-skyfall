@echo off
rem Claude-Skyfall one-click installer: double-click this file.
rem Runs install.ps1 for this session only (no system-wide execution-policy change).
setlocal
title Claude-Skyfall installer
cd /d "%~dp0"
set "PSEXE=powershell"
where pwsh >nul 2>nul && set "PSEXE=pwsh"
%PSEXE% -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set "CODE=%ERRORLEVEL%"
echo.
if not "%CODE%"=="0" echo Installation did not finish - read the messages above, fix the problem, then run install.bat again.
pause
exit /b %CODE%
