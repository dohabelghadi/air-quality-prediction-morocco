@echo off
title AirSense MA - Launcher
cd /d "%~dp0"
echo ==========================================
echo           AirSense MA Launcher
echo ==========================================

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    py -3.12 --version >nul 2>&1
    if not errorlevel 1 (
        py -3.12 -m venv .venv
    ) else (
        py -3.11 --version >nul 2>&1
        if errorlevel 1 (
            echo Install Python 3.11 or 3.12 before continuing.
            goto error
        )
        py -3.11 -m venv .venv
    )
)
if not exist ".venv\Scripts\python.exe" goto error
echo Installing dependencies...
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto error
echo Starting AirSense MA...
echo Open http://127.0.0.1:5000
.venv\Scripts\python.exe air_quality_web_app\app.py
if errorlevel 1 goto error
pause
exit /b 0
:error
echo.
echo An error occurred. Check the messages above.
pause
exit /b 1
