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
cd /d "%ROOT%RAG_LAB_Streamlit"
if not exist ".env" copy ".env.example" ".env" >nul
echo ===== RAG LAB Streamlit =====
echo Chay tren http://localhost:8501
"%PYTHON%" -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
if errorlevel 1 echo Loi: chay INSTALL.cmd truoc; kiem tra FastAPI da bat.
pause
