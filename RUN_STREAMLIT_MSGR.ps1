# Starts Streamlit. If old RAG LAB backend is not running, starts its existing GPU launcher.
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$python=Join-Path $root 'rag_lab_streamlit\.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { throw 'Chua cai Streamlit + Microsoft GraphRAG. Chay INSTALL_STREAMLIT_MSGR.ps1 truoc.' }
$running = @(Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue)
if ($running.Count -eq 0) {
    $gpu = Join-Path $root 'rag_lab\start_backend_gpu.ps1'
    if (Test-Path $gpu) {
        Write-Host 'Starting original RAG LAB FastAPI GPU backend in another terminal...' -ForegroundColor Cyan
        Start-Process -FilePath 'powershell.exe' -WorkingDirectory $root -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-NoExit','-File',('"'+$gpu+'"'))
        Start-Sleep -Seconds 4
    } else {
        Write-Warning 'Backend not listening on 8000 and no existing GPU launcher found. The legacy RAG page will be unavailable until backend is started.'
    }
} else {
    Write-Host 'Port 8000 already occupied: reusing existing RAG LAB backend (no process will be killed).' -ForegroundColor Green
}
Write-Host 'Ollama should already be running at http://127.0.0.1:11434' -ForegroundColor Cyan
Write-Host 'Launching Streamlit at http://127.0.0.1:8501' -ForegroundColor Green
& $python -m streamlit run (Join-Path $root 'rag_lab_streamlit\app.py') --server.address 127.0.0.1 --server.port 8501
