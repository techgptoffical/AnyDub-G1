@echo off
setlocal
where uv.exe >nul 2>nul
if not errorlevel 1 (
    uv run --no-project --python 3.11 "%~dp0setup_windows.py" %*
) else (
    py -3.11 "%~dp0setup_windows.py" %*
)
set "ANYDUB_SETUP_EXIT=%ERRORLEVEL%"
if not "%ANYDUB_SETUP_EXIT%"=="0" (
    echo Open INSTALL.md for prerequisites and alternate setup commands.
    pause
)
exit /b %ANYDUB_SETUP_EXIT%
