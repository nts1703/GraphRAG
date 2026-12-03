@echo off
title RAG LAB LAUNCHER

cd /d D:\Ki1_Nam4\Hoc_Sau\GraphRAG

echo Starting FastAPI...
start "RAG LAB Backend" cmd /k "D:\Ki1_Nam4\Hoc_Sau\GraphRAG\venv\Scripts\python.exe -m uvicorn rag_lab.backend.main:app --host 127.0.0.1 --port 8000"

echo Starting Streamlit...
start "RAG LAB Streamlit" cmd /k "D:\Ki1_Nam4\Hoc_Sau\GraphRAG\RAG_LAB_Streamlit_Citation_Graph\RUN_STREAMLIT.cmd"

echo.
echo RAG LAB services launched.
echo Open http://127.0.0.1:8501
pause
