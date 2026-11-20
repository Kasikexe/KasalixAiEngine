@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>&1
if errorlevel 1 (
    echo Python was not found on PATH. Install Python or add it to PATH, then try again.
    pause
    exit /b 1
)
python "%~dp0scripts\start_web.py" --model Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf %*
if errorlevel 1 (
    echo.
    echo The chat could not start. See the message above.
    pause
    exit /b 1
)
endlocal
