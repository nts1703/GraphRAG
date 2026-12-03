$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root "venv\Scripts\python.exe"
$Frontend = Join-Path $Root "rag_lab\frontend"
if (-not (Test-Path $Python)) { throw "Khong tim thay venv\Scripts\python.exe" }
if (-not (Test-Path (Join-Path $Frontend "package.json"))) { throw "Khong tim thay frontend package.json" }
function IsListening([int] $Port) {
    $tcp = [System.Net.Sockets.TcpClient]::new()
    try {
        $task = $tcp.ConnectAsync("127.0.0.1", $Port)
        return ($task.Wait(650) -and $tcp.Connected)
    } catch { return $false } finally { $tcp.Dispose() }
}
Write-Host "=== RAG LAB WEB 2 MODELS ===" -ForegroundColor Cyan
try {
    $null = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 3
    Write-Host 'Ollama: online' -ForegroundColor Green
} catch { Write-Warning 'Ollama chua phan hoi. Hay mo Ollama truoc.' }
if (-not (IsListening 8000)) {
    Write-Host 'Launching FastAPI :8000 ...'
    $cmd = '"' + $Python + '" -m uvicorn rag_lab.backend.main:app --host 127.0.0.1 --port 8000'
    Start-Process -FilePath 'cmd.exe' -WorkingDirectory $Root -ArgumentList @('/k', $cmd)
} else { Write-Host 'Port 8000 dang mo: khong chay trung. QUAN TRONG: hay restart backend cu neu chua tai ban va.' }
if (-not (IsListening 3000)) {
    Write-Host 'Launching Next.js :3000 ...'
    Start-Process -FilePath 'cmd.exe' -WorkingDirectory $Frontend -ArgumentList @('/k', 'npm run dev')
} else { Write-Host 'Port 3000 dang mo: khong chay trung. QUAN TRONG: hay restart Next.js cu neu chua tai ban va.' }
Write-Host 'Web: http://127.0.0.1:3000' -ForegroundColor Green
Start-Sleep -Seconds 2
Start-Process 'http://127.0.0.1:3000'
