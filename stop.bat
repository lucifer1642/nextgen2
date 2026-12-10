@echo off
REM Stops the IDSecure backend (port 8000) and UI (port 3001) started by start.bat.
echo Stopping IDSecure AI...
for %%P in (8000 3001) do (
  for /f "tokens=5" %%I in ('netstat -ano ^| findstr /R /C:":%%P .*LISTENING"') do taskkill /PID %%I /T /F >nul 2>&1
)
echo Stopped.
ping -n 3 127.0.0.1 >nul
