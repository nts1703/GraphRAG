# One click: use existing GraphRAG venv; isolate index in this ZIP folder.
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
# Do not compete with an already-running GraphRAG indexing job.
try {
    $running = @(Get-CimInstance Win32_Process -Filter "Name = 'graphrag.exe'" -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match '(?i)\bindex\b' })
    if ($running.Count -gt 0) {
        Write-Host 'Dang co GraphRAG index khac chay. Hay de lan do ket thuc truoc khi chay bo ZIP.' -ForegroundColor Yellow
        exit 3
    }
} catch { Write-Host 'Khong doc duoc danh sach process; tiep tuc preflight.' }
$candidates = @(
    (Join-Path $here '..\..\venv\Scripts\python.exe'),
    (Join-Path $here '..\venv\Scripts\python.exe'),
    (Join-Path $here '..\..\..\venv\Scripts\python.exe')
)
$py = $null
foreach ($item in $candidates) {
    if (Test-Path $item) { $py = (Resolve-Path $item).Path; break }
}
if (-not $py) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { $py = $cmd.Source }
}
if (-not $py) { throw 'Khong tim thay Python. Hay chay trong venv cua du an.' }
Write-Host "Python: $py" -ForegroundColor Cyan
& $py (Join-Path $here 'manager.py') demo
if ($LASTEXITCODE -ne 0) { Write-Host "KHONG THANH CONG (exit=$LASTEXITCODE), xem logs\index.log" -ForegroundColor Red; exit $LASTEXITCODE }
Write-Host 'HOAN THANH. Chay STATUS.ps1 de xem parquet va ASK.ps1 de hoi.' -ForegroundColor Green
