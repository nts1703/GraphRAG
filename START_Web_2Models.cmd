@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0START_Web_2Models.ps1"
if errorlevel 1 pause
