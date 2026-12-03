$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$pointer = Join-Path $Root '_RAG_LAB_WEB_LAST_BACKUP.txt'
if (-not (Test-Path $pointer)) { throw 'Khong co backup pointer.' }
$backup = (Get-Content $pointer -Raw).Trim()
$python = Join-Path $Root 'venv\Scripts\python.exe'
$patchFile = Join-Path $Root 'RAG_LAB_Web_2Models_PATCH\apply_patch.py'
& $python $patchFile --root $Root --rollback $backup
if ($LASTEXITCODE -ne 0) { throw 'Rollback failed' }
Write-Host 'Restart backend and frontend de khoi phuc giao dien cu.'
