@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0ROLLBACK_WEB_2MODELS.ps1"
if errorlevel 1 pause
