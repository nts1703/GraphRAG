param(
    [ValidateSet("Preview", "Move", "Restore")]
    [string]$Mode = "Preview"
)

$root = "D:\Ki1_Nam4\Hoc_Sau\GraphRAG"
$archive = Join-Path $root "kquantrong"

if (-not (Test-Path $root)) {
    throw "Khong tim thay thu muc GraphRAG"
}

New-Item -ItemType Directory -Force -Path $archive |
    Out-Null

# Danh sach can xem xet
$items = [System.Collections.Generic.List[string]]::new()

# 1. File ZIP cu o thu muc goc
Get-ChildItem -LiteralPath $root -File -Filter "*.zip" |
    Where-Object {
        $_.Name -match '^(RAG_LAB_|Microsoft_GraphRAG_)' -or
        $_.Name -eq "here.zip"
    } |
    ForEach-Object {
        $items.Add($_.FullName)
    }

# 2. File test/debug o thu muc goc
Get-ChildItem -LiteralPath $root -File |
    Where-Object {
        $_.Name -match '^(test|debug)[_-].*\.(py|ps1|ipynb)$'
    } |
    ForEach-Object {
        $items.Add($_.FullName)
    }

# 3. Thu muc test backend
$testDir = Join-Path $root "rag_lab\backend\tests"

if (Test-Path $testDir) {
    $items.Add($testDir)
}

# 4. Thu muc patch cu
$oldFolders = @(
    "RAG_LAB_Web_2Models_PATCH",
    "RAG_LAB_Streamlit_UI_FIX_V2"
)

foreach ($name in $oldFolders) {
    $path = Join-Path $root $name

    if (Test-Path $path) {
        $items.Add($path)
    }
}

if ($Mode -eq "Restore") {
    $manifest = Get-ChildItem -LiteralPath $archive `
        -Recurse -Filter "_manifest.json" -File |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1

    if (-not $manifest) {
        throw "Khong tim thay ban ghi khoi phuc"
    }

    $records = @(
        Get-Content -LiteralPath $manifest.FullName -Raw |
        ConvertFrom-Json
    )

    [array]::Reverse($records)

    foreach ($record in $records) {
        if (Test-Path -LiteralPath $record.Original) {
            Write-Warning "Da ton tai: $($record.Original)"
            continue
        }

        if (Test-Path -LiteralPath $record.Stored) {
            New-Item -ItemType Directory -Force `
                -Path (Split-Path $record.Original -Parent) |
                Out-Null

            Move-Item -LiteralPath $record.Stored `
                -Destination $record.Original

            Write-Host "RESTORED: $($record.Original)"
        }
    }

    Write-Host "HOAN TAT KHOI PHUC" -ForegroundColor Green
    exit
}

Write-Host ""
Write-Host "========== DANH SACH KHONG QUAN TRONG ==========" -ForegroundColor Cyan

$total = 0

foreach ($path in $items) {
    $relative = $path.Substring($root.Length + 1)

    if (Test-Path $path -PathType Container) {
        $size = (
            Get-ChildItem -LiteralPath $path -File -Recurse |
            Measure-Object Length -Sum
        ).Sum
    } else {
        $size = (Get-Item -LiteralPath $path).Length
    }

    $total += $size

    Write-Host ("{0:N2} MB | {1}" -f ($size / 1MB), $relative)
}

Write-Host ""
Write-Host ("TONG DUNG LUONG: {0:N2} MB" -f ($total / 1MB))
Write-Host "SO MUC: $($items.Count)"

if ($Mode -eq "Preview") {
    Write-Host ""
    Write-Host "CHI XEM TRUOC - CHUA CHUYEN FILE" -ForegroundColor Yellow
    exit
}

# 5. Chuyen file vao kquantrong
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$batch = Join-Path $archive $stamp

New-Item -ItemType Directory -Force -Path $batch |
    Out-Null

$moved = @()

foreach ($path in $items) {
    if (-not (Test-Path -LiteralPath $path)) {
        continue
    }

    $relative = $path.Substring($root.Length + 1)
    $destination = Join-Path $batch $relative

    New-Item -ItemType Directory -Force `
        -Path (Split-Path $destination -Parent) |
        Out-Null

    try {
        Move-Item -LiteralPath $path -Destination $destination -ErrorAction Stop

        $moved += [pscustomobject]@{
            Original = $path
            Stored = $destination
        }

        Write-Host "MOVED: $relative" -ForegroundColor Green
    }
    catch {
        Write-Warning "Khong chuyen duoc: $relative"
    }
    finally {
        $moved |
            ConvertTo-Json -Depth 5 |
            Set-Content -LiteralPath (Join-Path $batch "_manifest.json") -Encoding UTF8
    }
}

Write-Host ""
Write-Host "========== HOAN THANH ==========" -ForegroundColor Green
Write-Host "Da chuyen: $($moved.Count) muc"
Write-Host "Thu muc luu: $batch"
Write-Host "Khong xoa du lieu he thong."