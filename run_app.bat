@echo off
cd /d "%~dp0"
start "" http://127.0.0.1:8090/
python app.py --port 8090
pause
