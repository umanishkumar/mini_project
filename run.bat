@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================================
echo   BrandPulse - Virtual Env, API Keys, and Local Launcher
echo ============================================================
echo.

REM 1. Ensure .env exists for API keys
if not exist ".env" (
    if exist ".env.example" (
        copy ".env.example" ".env" >nul
        echo [Setup] Created .env from .env.example.
        echo [Setup] Open .env and add your API keys, then re-run run.bat.
    ) else (
        echo [Setup] Warning: .env not found. Create .env with GROQ_API_KEY, APIFY_API_TOKEN, etc.
    )
)

REM 2. Create Python virtual environment (.venv) if missing
if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Creating Python virtual environment ^(.venv^)...
    python -m venv .venv
    if errorlevel 1 (
        echo [Error] Failed to create .venv. Make sure Python is installed and on PATH.
        pause
        exit /b 1
    )
)

call ".venv\Scripts\activate.bat"

REM 3. Install Python packages if fastapi is not yet in .venv
python -c "import fastapi, sklearn, mlflow, pymongo, apscheduler" 2>nul
if errorlevel 1 (
    echo [2/4] Installing Python dependencies into .venv...
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
) else (
    echo [2/4] Python dependencies already installed in .venv.
)

REM 4. Train guard model if artifact is missing
if not exist "brandpulse\guardrails\artifacts\guard_model.joblib" (
    echo [3/4] Training BrandPulse Guard classifier...
    python scripts\train_models.py
) else (
    echo [3/4] Guard classifier artifact ready.
)

REM 5. Run demo readiness check (non-fatal)
echo [4/5] Running BrandPulse demo readiness check...
python scripts\demo_check.py || echo [Warn] demo_check exited with warnings; continuing.

REM 6. Install frontend dependencies if missing
if not exist "frontend\node_modules" (
    echo [5/5] Installing frontend npm dependencies...
    pushd frontend
    call npm install
    popd
) else (
    echo [5/5] Frontend dependencies already installed.
)

echo.
echo Starting BrandPulse servers...
echo   - Backend API : http://localhost:8000
echo   - API Docs    : http://localhost:8000/docs
echo   - React UI    : http://localhost:3000
echo.

start "BrandPulse Backend (Port 8000)" cmd /k "cd /d "%~dp0brandpulse" && "%~dp0.venv\Scripts\python.exe" -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload"
start "BrandPulse Frontend (Port 3000)" cmd /k "cd /d "%~dp0frontend" && npm run dev"

echo Servers launched in separate windows. Close those windows to stop them.
endlocal
