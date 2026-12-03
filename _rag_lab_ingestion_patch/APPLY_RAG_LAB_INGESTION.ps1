# Run from D:\Ki1_Nam4\Hoc_Sau\GraphRAG after extracting the patch into a staging folder.
$ErrorActionPreference = 'Stop'
$root = 'D:\Ki1_Nam4\Hoc_Sau\GraphRAG'
$src = $PSScriptRoot
$targetRoot = Join-Path $root 'rag_lab'
$python = Join-Path $root 'venv\Scripts\python.exe'
if (!(Test-Path "$targetRoot\backend\benchmark_core.py")) { throw 'Chua tim thay RAG LAB v1 trong project root.' }
if (!(Test-Path $python)) { throw 'Chua tim thay GraphRAG Python venv.' }
$timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$backupDir = Join-Path $root "rag_lab\_backups\ingestion_$timestamp"
$files = @(
 'rag_lab\backend\main.py',
 'rag_lab\backend\pipeline.py',
 'rag_lab\backend\ingest.py',
 'rag_lab\backend\ingest_cli.py',
 'rag_lab\frontend\app\page.tsx',
 'rag_lab\frontend\app\documents.tsx',
 'rag_lab\frontend\app\globals.css'
)
Write-Host 'RAG LAB INGESTION v2 - Safe patch installation' -ForegroundColor Cyan
Write-Host "Backup: $backupDir"
foreach ($rel in $files) {
    $from = Join-Path $src $rel
    $to = Join-Path $root $rel
    if (!(Test-Path $from)) { throw "Patch thieu file: $from" }
    if (Test-Path $to) {
        $saved = Join-Path $backupDir $rel
        New-Item -ItemType Directory -Path (Split-Path $saved -Parent) -Force | Out-Null
        Copy-Item $to $saved -Force
    }
}
foreach ($rel in $files) {
    $from = Join-Path $src $rel
    $to = Join-Path $root $rel
    New-Item -ItemType Directory -Path (Split-Path $to -Parent) -Force | Out-Null
    Copy-Item $from $to -Force
    Write-Host "Updated: $rel" -ForegroundColor Green
}
Set-Location $root
& $python -m pip install 'python-multipart>=0.0.9,<1' 'PyMuPDF>=1.24,<2' 'python-docx>=1.1,<2'
if ($LASTEXITCODE -ne 0) { throw 'Cai Python package that bai. Backup da luu.' }
& $python -m py_compile 'rag_lab\backend\main.py' 'rag_lab\backend\pipeline.py' 'rag_lab\backend\ingest.py' 'rag_lab\backend\ingest_cli.py'
if ($LASTEXITCODE -ne 0) { throw 'Python syntax check failed. Backup da luu.' }
Write-Host ''
Write-Host 'PATCH INSTALLED. Restart backend + frontend, then use the Document Management sidebar item.' -ForegroundColor Green
Write-Host 'GPU launcher has NOT been changed. Existing benchmark and Neo4j data have NOT been changed.'
Write-Host "Backups stored in: $backupDir"
