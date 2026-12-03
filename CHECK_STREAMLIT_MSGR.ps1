$ErrorActionPreference='Stop'
$root=Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$python=Join-Path $root 'rag_lab_streamlit\.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { throw 'Run INSTALL_STREAMLIT_MSGR.ps1 first' }
& $python -c 'import streamlit,graphrag,fitz,docx,requests,yaml; print("Streamlit + Microsoft GraphRAG modules imported OK")'
if ($LASTEXITCODE -ne 0) { throw 'Missing Python modules' }
& $python -m unittest discover -s (Join-Path $root 'rag_lab_streamlit\tests') -v
if ($LASTEXITCODE -ne 0) { throw 'Unit tests failed' }
foreach ($addr in @('http://127.0.0.1:8000/api/health','http://127.0.0.1:11434/api/tags')) {
    try { $r=Invoke-RestMethod $addr -TimeoutSec 5; Write-Host ('OK: '+$addr) -ForegroundColor Green }
    catch { Write-Warning ('Not ready: '+$addr+' '+ $_.Exception.Message) }
}
Write-Host 'The actual GraphRAG index/query is checked in the Microsoft sidebar after creating documents and an index.'
