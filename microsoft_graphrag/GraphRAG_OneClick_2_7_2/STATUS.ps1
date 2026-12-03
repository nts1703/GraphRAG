$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$candidates = @((Join-Path $here '..\..\venv\Scripts\python.exe'),(Join-Path $here '..\venv\Scripts\python.exe'))
$py = $null
foreach($p in $candidates){if(Test-Path $p){$py=(Resolve-Path $p).Path;break}}
if(-not $py){$py='python'}
$env:PYTHONIOENCODING='utf-8'
& $py (Join-Path $here 'manager.py') status
