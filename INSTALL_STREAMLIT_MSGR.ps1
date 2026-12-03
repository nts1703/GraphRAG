# RAG LAB Streamlit + official Microsoft GraphRAG v3.3.0
# ADDITIVE. Does not install/overwrite original RAG LAB, FAISS, Neo4j, benchmark.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$target = Join-Path $root 'rag_lab_streamlit'
$requirements = Join-Path $target 'requirements.txt'
if (-not (Test-Path $requirements)) { throw 'Giai nen ZIP vao goc D:\Ki1_Nam4\Hoc_Sau\GraphRAG truoc.' }
if (-not (Test-Path (Join-Path $root 'rag_lab\backend\main.py'))) {
    Write-Warning 'Khong tim thay RAG LAB backend cu. Can co v3 de chay 3 pp cu.'
}
Write-Host '[1/6] Finding Python 3.11+ (separate from legacy Python 3.10)...' -ForegroundColor Cyan
if (-not (Get-Command py -ErrorAction SilentlyContinue)) { throw 'Khong tim thay Python launcher (py). Hay cai Python 3.11 64-bit tu python.org va bat launcher.' }
$launcher = $null
foreach ($ver in @('3.11','3.12','3.13')) {
    try {
        $check = & py ('-'+$ver) -c 'import sys; print(sys.version.split()[0])' 2>&1
        if ($LASTEXITCODE -eq 0) { $launcher = $ver; break }
    } catch { continue }
}
if (-not $launcher) {
    throw 'Microsoft GraphRAG 3.3.0 can Python 3.11+ (3.11/3.12/3.13). Cai Python 3.11 64-bit tu https://www.python.org/downloads/windows/, chon Add Python to PATH va Python Launcher. Python 3.10 cu se duoc giu nguyen.'
}
Write-Host ('Using Python '+$launcher) -ForegroundColor Green
$venv = Join-Path $target '.venv'
$python = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path $python)) {
    Write-Host '[2/6] Creating dedicated virtual environment...' -ForegroundColor Cyan
    & py ('-'+$launcher) -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw 'Cannot create .venv' }
} else { Write-Host '[2/6] Reusing the dedicated .venv' }
if (-not (Test-Path $python)) { throw 'Cannot find new Python venv' }
Write-Host '[3/6] Installing Streamlit and official Microsoft GraphRAG from PyPI...' -ForegroundColor Cyan
& $python -m pip install --disable-pip-version-check --upgrade pip
if ($LASTEXITCODE -ne 0) { Write-Warning 'Could not upgrade pip. Trying requirements anyway.' }
& $python -m pip install --disable-pip-version-check -r $requirements
if ($LASTEXITCODE -ne 0) { throw 'Pip install failed. See pip conflict details above and verify Python version; original project unchanged.' }
Write-Host '[4/6] Checking official CLI...' -ForegroundColor Cyan
$graphrag = Join-Path $venv 'Scripts\graphrag.exe'
if (-not (Test-Path $graphrag)) { throw 'graphrag.exe not found after installation.' }
& $graphrag --help | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Official GraphRAG CLI failed.' }
Write-Host '[5/6] Checking source syntax and unit tests...' -ForegroundColor Cyan
& $python -m compileall -q (Join-Path $target 'app.py') (Join-Path $target 'ms_official.py') (Join-Path $target 'classic_api.py')
if ($LASTEXITCODE -ne 0) { throw 'Python syntax error' }
& $python -m unittest discover -s (Join-Path $target 'tests') -v
if ($LASTEXITCODE -ne 0) { throw 'Local unit tests failed' }
Write-Host '[6/6] Ready.' -ForegroundColor Green
Write-Host ''
Write-Host 'Run:' -ForegroundColor Yellow
Write-Host ('  powershell -NoProfile -ExecutionPolicy Bypass -File "'+ (Join-Path $root 'RUN_STREAMLIT_MSGR.ps1')+'"')
Write-Host 'Website: http://127.0.0.1:8501'
Write-Host 'If Ollama lacks embeddings, run: ollama pull bge-m3'
Write-Host 'GraphRAG index creation is a separate step in the Microsoft page.'
