@echo off
cd /d "%~dp0rag_lab\frontend"
call npm run dev
if errorlevel 1 pause
