# =====================================================================
# PC上で MSM_*.py / GSM_*.py を編集・追加した後にクラウドへ一括反映するスクリプト
# 使い方:
#   powershell -ExecutionPolicy Bypass -File cloud/sync_to_github.ps1
# =====================================================================

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir

Write-Host "1/3 スクリプトカタログ (docs/catalog.json) を最新状態に更新中..." -ForegroundColor Cyan
python -X utf8 cloud/catalog_builder.py

Write-Host "2/3 Git 変更差分を確認中..." -ForegroundColor Cyan
git add .
$status = git status --porcelain
if (-not $status) {
    Write-Host "変更はありません。クラウド側はすでに最新です。" -ForegroundColor Green
    exit 0
}

$ts = Get-Date -Format "yyyy-MM-dd HH:mm"
Write-Host "3/3 GitHub へ変更をコミット & Push 中..." -ForegroundColor Cyan
git commit -m "Update GPV scripts & catalog ($ts)"
git push

Write-Host "✅ GitHub クラウドおよび Android PWA カタログへの反映が完了しました！" -ForegroundColor Green
