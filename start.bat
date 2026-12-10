@echo off
REM ======================================================================
REM  IDSecure AI - one-click start
REM  Double-click: starts the backend (port 8000) and the UI (port 3001),
REM  waits until both answer, then opens the browser by itself.
REM  To stop everything: double-click stop.bat (or close the two
REM  minimised "IDSecure" windows on the taskbar).
REM ======================================================================
setlocal
title IDSecure AI launcher
cd /d "%~dp0"

echo.
echo   IDSecure AI - starting up
echo   -------------------------

REM ---- 1. Tools present? ------------------------------------------------
where python >nul 2>&1 || (echo   [x] Python not found. Install Python 3.11 and tick "Add to PATH". & goto fail)
where npm    >nul 2>&1 || (echo   [x] Node.js not found. Install Node.js 18+ from nodejs.org. & goto fail)

REM ---- 2. Already running? Then just open the browser --------------------
curl -s -o nul -f http://127.0.0.1:8000/api/health && curl -s -o nul http://127.0.0.1:3001 && (
  echo   Already running - opening the browser.
  start "" http://localhost:3001
  goto done
)

REM ---- 3. First-run setup (only does work when something is missing) ----
python -c "import fastapi, onnxruntime, cv2, lightgbm" >nul 2>&1 || (
  echo   Installing Python packages ^(first run only^)...
  python -m pip install -r requirements.txt || goto fail
)
REM Downloads only the model files that are missing (about 1 GB on the first run, nothing after).
echo   Checking model weights ^(first run downloads about 1 GB^)...
python scripts\fetch_models.py || goto fail

pushd frontend
if not exist node_modules (
  echo   Installing UI packages ^(first run only^)...
  call npm install || (popd & goto fail)
)
REM Rebuild the UI if there is no build yet or the source changed since the last build.
set NEED_BUILD=0
if not exist .next\BUILD_ID set NEED_BUILD=1
if "%NEED_BUILD%"=="1" goto build_check_done
powershell -NoProfile -Command "$b=(Get-Item .next\BUILD_ID).LastWriteTime; if(Get-ChildItem app,components,services,types,tailwind.config.ts,next.config.mjs -Recurse -File | ?{ $_.LastWriteTime -gt $b } | select -First 1){exit 1}"
if errorlevel 1 set NEED_BUILD=1
:build_check_done
if "%NEED_BUILD%"=="1" (
  echo   Building the UI ^(about a minute^)...
  call npm run build || (popd & goto fail)
)
popd

REM ---- 4. Start both servers in their own minimised windows ---------------
curl -s -o nul -f http://127.0.0.1:8000/api/health || (
  echo   Starting backend on port 8000...
  start "IDSecure backend - close to stop" /min /d "%~dp0." cmd /k python nextgen.py serve --host 127.0.0.1 --port 8000
)
curl -s -o nul http://127.0.0.1:3001 || (
  echo   Starting UI on port 3001...
  start "IDSecure UI - close to stop" /min /d "%~dp0frontend" cmd /k npx next start -H 0.0.0.0 -p 3001
)

REM ---- 5. Wait for both, then open the browser -----------------------------
echo   Loading the AI models (about 20-40 seconds)...
set /a TRIES=0
:wait
set /a TRIES+=1
if %TRIES% gtr 100 (
  echo   [x] Still not ready after 5 minutes. Check the two minimised IDSecure windows for errors.
  goto fail
)
ping -n 4 127.0.0.1 >nul
curl -s -o nul -f http://127.0.0.1:8000/api/health || goto wait
curl -s -o nul http://127.0.0.1:3001 || goto wait

echo   Ready - opening the browser.
start "" http://localhost:3001
goto done

:fail
echo.
echo   Start-up failed. Read the message above, fix it, and double-click start.bat again.
pause
exit /b 1

:done
REM Close this launcher window after a moment; the servers keep running.
ping -n 4 127.0.0.1 >nul
exit /b 0
