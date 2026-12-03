@echo off
setlocal
chcp 65001 >nul
set "ROOT=%~dp0"
set "PROJECT=D:\Ki1_Nam4\Hoc_Sau\GraphRAG"
set "PYTHON=%PROJECT%\venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  where python >nul 2>&1
  if errorlevel 1 (echo Khong tim thay Python! & pause & exit /b 1)
  set "PYTHON=python"
)
"%PYTHON%" -m pip install -r "%ROOT%RAG_LAB_Streamlit\requirements.txt"
if errorlevel 1 (echo Loi cai thu vien & pause & exit /b 1)
if not exist "%ROOT%RAG_LAB_Streamlit\.env" copy "%ROOT%RAG_LAB_Streamlit\.env.example" "%ROOT%RAG_LAB_Streamlit\.env" >nul
echo ===== CAI DAT HOAN THANH =====
echo Hay chay RUN_STREAMLIT.cmd
pause
