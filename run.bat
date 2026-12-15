@echo off
rem Starts Claude-Skyfall from its virtual environment. Extra arguments are passed to main.py.
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Claude-Skyfall is not installed yet - starting the installer.
    call "%~dp0install.bat"
    exit /b
)

rem Pick up an API key saved after this window's environment was created.
if not defined ANTHROPIC_API_KEY call :read_key
if defined ANTHROPIC_API_KEY goto launch

rem Signed in with the browser (ant auth login)? `ant auth status` prints the credential in use, or null.
set "ANT=ant"
if exist "%LOCALAPPDATA%\Programs\ant\ant.exe" set "ANT=%LOCALAPPDATA%\Programs\ant\ant.exe"
set "CRED=null"
for /f "delims=" %%C in ('""%ANT%" auth status --transform credential --raw-output 2>nul"') do set "CRED=%%C"
if not "%CRED%"=="null" goto launch

echo Claude-Skyfall is not connected to Claude yet.
set "PSEXE=powershell"
where pwsh >nul 2>nul && set "PSEXE=pwsh"
%PSEXE% -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" -SignIn
if errorlevel 1 (
    echo.
    echo Skyfall needs to be connected to Claude before it can run. Open it again to retry.
    pause
    exit /b 1
)
call :read_key

:launch
set "SKYFALL_ARGS="
if exist ".venv\skyfall_args.txt" set /p SKYFALL_ARGS=<".venv\skyfall_args.txt"
title Claude-Skyfall
".venv\Scripts\python.exe" main.py %SKYFALL_ARGS% %*
if errorlevel 1 pause
exit /b

:read_key
for /f "tokens=2,*" %%A in ('reg query HKCU\Environment /v ANTHROPIC_API_KEY 2^>nul ^| find "REG_SZ"') do set "ANTHROPIC_API_KEY=%%B"
exit /b 0
