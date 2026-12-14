@echo off
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at "%~dp0venv\Scripts\python.exe".
    pause
    exit /b 1
)
echo [1/2] Generating NetraAI Model Health Audit Report...
".\venv\Scripts\python.exe" "previous run and report\generate_model_report.py" %*
echo.
echo [2/2] Generating NetraAI Viva & Explanation PDF Guide...
".\venv\Scripts\python.exe" "previous run and report\generate_explanation_pdf.py"
if errorlevel 1 (
    echo.
    echo [ERROR] PDF report generation failed.
) else (
    echo.
    echo [OK] Reports generated in "diagnostics\" and "previous run and report\model_explanation_guide.pdf".
)
pause
