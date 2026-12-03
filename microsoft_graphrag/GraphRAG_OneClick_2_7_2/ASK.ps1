param([ValidateSet('local','global','basic')][string]$Method='local', [string]$Question='')
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$candidates = @((Join-Path $here '..\..\venv\Scripts\python.exe'),(Join-Path $here '..\venv\Scripts\python.exe'))
$py=$null
foreach($p in $candidates){if(Test-Path $p){$py=(Resolve-Path $p).Path;break}}
if(-not $py){$py='python'}
if(-not $Question){$Question=Read-Host 'Nhap cau hoi'}
$env:PYTHONIOENCODING='utf-8'
& $py (Join-Path $here 'manager.py') query --method $Method --question $Question
