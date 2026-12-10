@echo off
echo Starting IDSecure AI Frontend (Next.js)...
cd /d "%~dp0\..\frontend"
if not exist "node_modules" (
    echo Installing frontend dependencies...
    call npm install
)
call npm run dev
pause
