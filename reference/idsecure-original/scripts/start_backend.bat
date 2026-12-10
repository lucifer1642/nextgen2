@echo off
echo Starting IDSecure AI Backend (FastAPI + MongoDB)...
cd /d "%~dp0\.."
if not exist ".venv" (
    echo Creating Python virtual environment...
    python -m venv .venv
)
call .venv\Scripts\activate
pip install -r backend\requirements.txt
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
pause
