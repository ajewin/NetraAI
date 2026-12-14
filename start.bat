@echo off
setlocal
cd /d "%~dp0"

if not exist "venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found in "%~dp0venv".
    pause
    exit /b 1
)

call "venv\Scripts\activate.bat"

echo Starting AI-Powered Incident Surveillance System...
echo Opening http://127.0.0.1:8000 in your browser...
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"

uvicorn backend.main:app --host 0.0.0.0 --port 8000
endlocal
