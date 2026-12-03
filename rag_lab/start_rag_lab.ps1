# Chay sau khi da npm install va pip install cac dependency.
$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$FrontEnd = Join-Path $PSScriptRoot 'frontend'
$Candidates = @(
    (Join-Path $ProjectRoot 'venv\Scripts\python.exe'),
    (Join-Path $ProjectRoot '.venv\Scripts\python.exe'),
    (Join-Path $ProjectRoot '.venv_ragas\Scripts\python.exe')
)
$Python = $Candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Python) { throw "Khong tim thay Python venv. Xem README.md de cai dat." }
if (-not (Test-Path (Join-Path $FrontEnd 'node_modules'))) {
    throw "Frontend chua npm install. Chay: cd rag_lab\frontend; npm install"
}
$BackendCommand = "Set-Location -LiteralPath '$ProjectRoot'; & '$Python' -m uvicorn rag_lab.backend.main:app --host 127.0.0.1 --port 8000"
$FrontendCommand = "Set-Location -LiteralPath '$FrontEnd'; npm run dev"
Write-Host "Project root: $ProjectRoot" -ForegroundColor Cyan
Write-Host "Python: $Python" -ForegroundColor Cyan
Start-Process powershell.exe -ArgumentList @('-NoExit','-ExecutionPolicy','Bypass','-Command', $BackendCommand)
Start-Process powershell.exe -ArgumentList @('-NoExit','-ExecutionPolicy','Bypass','-Command', $FrontendCommand)
Write-Host "Da mo hai cua so server. Mo trinh duyet: http://127.0.0.1:3000" -ForegroundColor Green
