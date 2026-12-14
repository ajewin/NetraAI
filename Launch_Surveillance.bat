@echo off
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at "%~dp0venv\Scripts\python.exe".
    pause
    exit /b 1
)
".\venv\Scripts\python.exe" launcher.py
if errorlevel 1 (
    echo.
    echo [ERROR] Launcher exited with an error.
    pause
)
