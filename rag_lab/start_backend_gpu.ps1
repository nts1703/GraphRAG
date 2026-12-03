$ROOT = "D:\Ki1_Nam4\Hoc_Sau\GraphRAG"
Set-Location $ROOT

$env:RAG_GRAPH_FILE = "$ROOT\rag_lab\backend\query_engine_graph_web.py"
$env:RAG_LLM_MODEL = "qwen2.5:3b"
$env:RAG_OLLAMA_NUM_GPU = "-1"

& "$ROOT\venv\Scripts\python.exe" -m uvicorn `
    rag_lab.backend.main:app `
    --host 127.0.0.1 `
    --port 8000
