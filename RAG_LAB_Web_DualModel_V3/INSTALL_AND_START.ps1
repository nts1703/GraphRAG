param(
    [string]$Root = "D:\Ki1_Nam4\Hoc_Sau\GraphRAG"
)
$ErrorActionPreference = 'Stop'
$Root = [System.IO.Path]::GetFullPath($Root).TrimEnd('\')
$pack = $PSScriptRoot
$patch = Join-Path $pack 'patch'

function Fail([string]$message) {
    Write-Host "ERROR: $message" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path -LiteralPath (Join-Path $Root 'rag_lab\frontend\app\page.tsx'))) {
    Fail "Khong tim thay rag_lab/frontend/app/page.tsx trong $Root"
}
if (-not (Test-Path -LiteralPath (Join-Path $Root 'rag_lab\backend\main.py'))) {
    Fail "Khong tim thay rag_lab/backend/main.py trong $Root"
}
if (-not (Test-Path -LiteralPath $patch)) {
    Fail "Khong tim thay thu muc patch, vui long giai nen ZIP day du."
}

$oldPage = Get-Content -LiteralPath (Join-Path $Root 'rag_lab\frontend\app\page.tsx') -Raw -Encoding UTF8
$oldBackend = Get-Content -LiteralPath (Join-Path $Root 'rag_lab\backend\main.py') -Raw -Encoding UTF8
if (-not $oldPage.Contains('function Diagnostics(') -or -not $oldPage.Contains('function Sidebar(') -or -not $oldBackend.Contains('class AskRequest(')) {
    Fail "Ma nguon tren may khong khop here.zip. Khong ghi de de tranh mat du lieu."
}

# A running backend won't reload; a dev frontend can hydrate across versions.
# Refuse to patch live services. This also protects other applications on ports.
foreach ($port in @(8000, 3000)) {
    $busy = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    if ($busy) {
        Fail "Cong $port dang duoc su dung. Hay nhan Ctrl+C o cua so FastAPI/Next.js cu, sau do chay lai INSTALL_AND_START.ps1."
    }
}

$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$backupRel = "_backups_web_dual_model\$stamp"
$backupPath = Join-Path $Root $backupRel
New-Item -ItemType Directory -Force -Path $backupPath | Out-Null

$changes = @()
$sourceFiles = @(Get-ChildItem -LiteralPath $patch -Recurse -File)
if ($sourceFiles.Count -lt 7) { Fail "Goi patch khong day du." }
$launchers = @('START_Web.cmd', 'RUN_RAG_BACKEND.cmd', 'RUN_RAG_FRONTEND.cmd')
foreach ($fileName in $launchers) {
    if (-not (Test-Path -LiteralPath (Join-Path $pack $fileName))) { Fail "Thieu $fileName" }
}

try {
    foreach ($src in $sourceFiles) {
        $relative = $src.FullName.Substring($patch.Length + 1)
        if ($relative.Contains('..')) { throw "Unsafe path: $relative" }
        $dst = Join-Path $Root $relative
        $backupDst = Join-Path $backupPath $relative
        $existed = Test-Path -LiteralPath $dst -PathType Leaf
        if ($existed) {
            New-Item -ItemType Directory -Force -Path (Split-Path $backupDst -Parent) | Out-Null
            Copy-Item -LiteralPath $dst -Destination $backupDst -Force
        }
        $changes += [pscustomobject]@{ path=$relative; existed=$existed }
        New-Item -ItemType Directory -Force -Path (Split-Path $dst -Parent) | Out-Null
        Copy-Item -LiteralPath $src.FullName -Destination $dst -Force
        Write-Host "Patched: $relative" -ForegroundColor Cyan
    }
    foreach ($fileName in $launchers) {
        $dst = Join-Path $Root $fileName
        $backupDst = Join-Path $backupPath $fileName
        $existed = Test-Path -LiteralPath $dst -PathType Leaf
        if ($existed) { Copy-Item -LiteralPath $dst -Destination $backupDst -Force }
        $changes += [pscustomobject]@{ path=$fileName; existed=$existed }
        Copy-Item -LiteralPath (Join-Path $pack $fileName) -Destination $dst -Force
    }
    $manifest = [pscustomobject]@{ root=$Root; backup=$backupPath; installed=(Get-Date).ToString('s'); files=$changes }
    $manifest | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $Root 'WEB_DUAL_MODEL_LAST_INSTALL.json') -Encoding UTF8
}
catch {
    Write-Host "INSTALL ERROR: $($_.Exception.Message)" -ForegroundColor Red
    for ($i=$changes.Count-1; $i -ge 0; $i--) {
        $item = $changes[$i]
        $dst = Join-Path $Root $item.path
        $old = Join-Path $backupPath $item.path
        if ($item.existed -and (Test-Path -LiteralPath $old)) {
            Copy-Item -LiteralPath $old -Destination $dst -Force
        } elseif (-not $item.existed) {
            Remove-Item -LiteralPath $dst -Force -ErrorAction SilentlyContinue
        }
    }
    exit 1
}

Write-Host ""
Write-Host "========== PATCH APPLIED ========== " -ForegroundColor Green
Write-Host "Backup: $backupPath"
Write-Host "Mo hinh: qwen2.5:3b / qwen2.5:7b"
Write-Host "Giao dien cu + 2 radio + bo menu Sau + diagnostic ben phai"
Write-Host "Khong sua .env, FAISS, Neo4j, indexes, Ollama."
Write-Host ""
Write-Host "Starting START_Web.cmd..." -ForegroundColor Green
& (Join-Path $Root 'START_Web.cmd')
