@echo off
cd /d "%~dp0"
"%~dp0venv\Scripts\python.exe" -m uvicorn rag_lab.backend.main:app --host 127.0.0.1 --port 8000
if errorlevel 1 pause
