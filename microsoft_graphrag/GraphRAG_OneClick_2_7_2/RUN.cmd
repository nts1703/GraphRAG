@echo off
chcp 65001 >nul
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0START.ps1"
echo.
if errorlevel 1 echo Graphrag chua hoan thanh. Xem logs\index.log.
echo Nhan phim bat ky de dong cua so.
pause >nul
