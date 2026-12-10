@echo off
cd /d %~dp0frontend
if not exist node_modules call npm install
if not exist .next\BUILD_ID call npm run build
npx next start -H 0.0.0.0 -p 3001
