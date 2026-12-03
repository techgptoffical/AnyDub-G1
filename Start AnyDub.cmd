@echo off
setlocal
set "ANYDUB_ROOT=%~dp0"
if /i "%~1"=="/installed" if not defined ANYDUB_DATA_HOME set "ANYDUB_DATA_HOME=%LOCALAPPDATA%\AnyDub G-1\Data"
if not exist "%ANYDUB_ROOT%.venv\Scripts\pythonw.exe" (
    echo Run Setup AnyDub.cmd before launching AnyDub G-1.
    pause
    exit /b 1
)
start "" "%ANYDUB_ROOT%.venv\Scripts\pythonw.exe" "%ANYDUB_ROOT%desktop.py"
