@echo off
setlocal
set "ROOT=%~dp0"
title RAG LAB WEB - Qwen2.5 3B + 7B
if not exist "%ROOT%venv\Scripts\python.exe" goto missing_python
if not exist "%ROOT%rag_lab\frontend\package.json" goto missing_frontend

echo ----------------------------------------
echo RAG LAB Web - Dual Model Launcher
echo FastAPI 8000 / Next.js 3000
echo ----------------------------------------
powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"
if errorlevel 1 (
  echo Starting FastAPI...
  start "RAG LAB Backend" cmd /k call "%ROOT%RUN_RAG_BACKEND.cmd"
) else (
  echo FastAPI port 8000 is already occupied - not spawning duplicate.
)
powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort 3000 -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"
if errorlevel 1 (
  echo Starting Next.js...
  start "RAG LAB Frontend" cmd /k call "%ROOT%RUN_RAG_FRONTEND.cmd"
) else (
  echo Next.js port 3000 is already occupied - not spawning duplicate.
)
echo Opening http://127.0.0.1:3000
timeout /t 4 /nobreak >nul
start "" http://127.0.0.1:3000
exit /b 0
:missing_python
echo ERROR: %ROOT%venv\Scripts\python.exe not found.
pause
exit /b 1
:missing_frontend
echo ERROR: %ROOT%rag_lab\frontend\package.json not found.
pause
exit /b 1
