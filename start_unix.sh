#!/usr/bin/env bash
cd "$(dirname "$0")"
python3 -c "import fastapi, uvicorn, httpx" 2>/dev/null || pip3 install -r requirements.txt
python3 lbohali.py