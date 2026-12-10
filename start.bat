@echo off
REM IDSecure AI: starts backend (port 8000, internal) + UI (port 3001) and opens ONE URL.
REM The UI listens on all interfaces, so other machines can use http://<this-pc-ip>:3001
cd /d %~dp0
start "IDSecure backend" cmd /k python nextgen.py serve --host 127.0.0.1 --port 8000
cd frontend
if not exist node_modules call npm install
if not exist .next\BUILD_ID call npm run build
start "IDSecure UI" cmd /k npx next start -H 0.0.0.0 -p 3001

REM Wait until the models are loaded (about 25 s) before opening the browser.
echo Waiting for the backend to load the models...
:wait
timeout /t 3 /nobreak >nul
curl -s -o nul -f http://127.0.0.1:8000/api/health || goto wait
echo Ready.
start http://localhost:3001
