@echo off
REM AgriGuard AI — quick start script for Windows
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo Python not found. Install Python 3.10+ from https://www.python.org/downloads/
        pause
        exit /b 1
    )
)

echo Installing dependencies...
venv\Scripts\pip install -r requirements.txt -q

if not exist ".env" (
    copy .env.example .env
    echo Created .env from .env.example
)

echo.
echo Starting AgriGuard AI...
echo Open http://localhost:8501 in your browser
echo.
venv\Scripts\streamlit run app.py
