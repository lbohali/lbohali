@echo off
title lbohali Context-Cleaner Proxy & Web UI (Port 8085)
cd /d "%~dp0"
python -c "import fastapi, uvicorn, httpx" 2>nul || pip install -r requirements.txt
start "" http://127.0.0
python lbohali.py
pause