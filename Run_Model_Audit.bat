@echo off
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at "%~dp0venv\Scripts\python.exe".
    pause
    exit /b 1
)
echo Running NetraAI Model Health & Stress-Test Audit...
echo.
".\venv\Scripts\python.exe" diagnostics\model_health_audit.py %*
echo.
if errorlevel 1 (
    echo [WARNING] Audit finished with one or more failed checks. Review diagnostics\MODEL_HEALTH_REPORT.md.
) else (
    echo [OK] Audit completed cleanly. Reports saved in diagnostics\.
)
pause
