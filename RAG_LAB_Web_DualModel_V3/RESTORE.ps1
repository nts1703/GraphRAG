param([string]$Root = 'D:\Ki1_Nam4\Hoc_Sau\GraphRAG')
$ErrorActionPreference = 'Stop'
$Root = [System.IO.Path]::GetFullPath($Root).TrimEnd('\')
$manifestPath = Join-Path $Root 'WEB_DUAL_MODEL_LAST_INSTALL.json'
if (-not (Test-Path -LiteralPath $manifestPath)) {
    throw 'Khong tim thay manifest sao luu. Khong thay doi tep nao.'
}
foreach ($port in @(8000, 3000)) {
    if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) {
        throw "Cong $port dang chay. Hay dung backend/frontend truoc khi khoi phuc."
    }
}
$manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($manifest.root -ne $Root) { throw 'Duong dan root khong khop manifest.' }
foreach ($item in $manifest.files) {
    $dst = Join-Path $Root $item.path
    $old = Join-Path $manifest.backup $item.path
    if ($item.existed) {
        if (-not (Test-Path -LiteralPath $old)) { throw "Thieu ban sao luu: $old" }
        Copy-Item -LiteralPath $old -Destination $dst -Force
    } else {
        Remove-Item -LiteralPath $dst -Force -ErrorAction SilentlyContinue
    }
    Write-Host "Restored: $($item.path)"
}
$archived = Join-Path $manifest.backup 'WEB_DUAL_MODEL_INSTALL_RECORD.json'
Copy-Item -LiteralPath $manifestPath -Destination $archived -Force
Remove-Item -LiteralPath $manifestPath -Force
Write-Host 'DA KHOI PHUC BAN TRUOC. Khong xoa du lieu RAG.' -ForegroundColor Green
