# RAG LAB v3 - incremental patch; does not touch the research corpus or GPU launcher.
$ErrorActionPreference = 'Stop'
$root = 'D:\Ki1_Nam4\Hoc_Sau\GraphRAG'
$patch = $PSScriptRoot
$python = Join-Path $root 'venv\Scripts\python.exe'
$front = Join-Path $root 'rag_lab\frontend'
Set-Location $root
if (!(Test-Path $python)) { throw "Python venv not found: $python" }
foreach ($required in @('rag_lab\backend\ingest.py', 'rag_lab\backend\benchmark_core.py', 'rag_lab\frontend\app\documents.tsx')) {
    if (!(Test-Path (Join-Path $root $required))) {
        throw "RAG LAB v2 is required. Missing: $required"
    }
}
# Avoid mixed imports or stale Next.js bundles during in-place patch installation.
foreach ($port in @(8000, 3000)) {
    $listening = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    if ($listening) { throw "Please stop the web backend/frontend on port $port first (Ctrl+C); then rerun this script." }
}
$files = @(
 'rag_lab\backend\main.py',
 'rag_lab\backend\pipeline.py',
 'rag_lab\backend\ingest.py',
 'rag_lab\backend\requirements.txt',
 'rag_lab\backend\language.py',
 'rag_lab\backend\streaming.py',
 'rag_lab\backend\tests\test_api.py',
 'rag_lab\backend\tests\test_streaming.py',
 'rag_lab\frontend\app\page.tsx',
 'rag_lab\frontend\app\documents.tsx',
 'rag_lab\frontend\app\globals.css'
)
$backup = Join-Path $root ('rag_lab\_backups\v3_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
$state = @()
foreach ($rel in $files) {
    $from = Join-Path $patch $rel
    $to = Join-Path $root $rel
    if (!(Test-Path $from)) { throw "Patch file is missing: $from" }
    $exists = Test-Path $to
    if ($exists) {
        $old = Join-Path $backup $rel
        New-Item -ItemType Directory -Path (Split-Path $old -Parent) -Force | Out-Null
        Copy-Item -LiteralPath $to -Destination $old -Force
    }
    $state += [pscustomobject]@{ Rel = $rel; Exists = $exists }
}
Write-Host "Backup directory: $backup" -ForegroundColor Cyan
try {
    foreach ($item in $state) {
        $from = Join-Path $patch $item.Rel
        $to = Join-Path $root $item.Rel
        New-Item -ItemType Directory -Path (Split-Path $to -Parent) -Force | Out-Null
        Copy-Item -LiteralPath $from -Destination $to -Force
        Write-Host "Patched: $($item.Rel)" -ForegroundColor Green
    }
    Write-Host 'Installing only new Python dependencies...' -ForegroundColor Cyan
    & $python -m pip install 'ollama>=0.4,<1' 'langdetect==1.0.9'
    if ($LASTEXITCODE -ne 0) { throw 'Python package installation failed' }
    & $python -m py_compile 'rag_lab\backend\main.py' 'rag_lab\backend\pipeline.py' 'rag_lab\backend\ingest.py' 'rag_lab\backend\language.py' 'rag_lab\backend\streaming.py'
    if ($LASTEXITCODE -ne 0) { throw 'Python syntax check failed' }
    if (Test-Path (Join-Path $front 'node_modules')) {
        Write-Host 'Running frontend TypeScript validation...' -ForegroundColor Cyan
        Push-Location $front
        try {
            & npm.cmd run typecheck
            if ($LASTEXITCODE -ne 0) { throw 'TypeScript check failed' }
        }
        finally { Pop-Location }
    } else {
        Write-Warning 'Frontend node_modules is absent; run npm install then npm run typecheck.'
    }
    Write-Host ''
    Write-Host 'RAG LAB v3 INSTALLED.' -ForegroundColor Green
    Write-Host 'Source text preserved. Token streaming and ingestion phase progress enabled.'
    Write-Host 'GPU launcher, original FAISS/Neo4j data, RAGAS scores: NOT CHANGED.'
    Write-Host "Backup: $backup"
}
catch {
    Write-Warning "Installation failed: $_"
    Write-Warning 'Restoring previous files from backup.'
    foreach ($item in $state) {
        $to = Join-Path $root $item.Rel
        if ($item.Exists) {
            Copy-Item -LiteralPath (Join-Path $backup $item.Rel) -Destination $to -Force
        } elseif (Test-Path $to) {
            Remove-Item -LiteralPath $to -Force
        }
    }
    throw
}
