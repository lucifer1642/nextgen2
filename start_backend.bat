@echo off
cd /d %~dp0
python nextgen.py serve --host 127.0.0.1 --port 8000
