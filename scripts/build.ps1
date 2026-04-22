# IdeaSpark 打包脚本 (PowerShell)
# 用法：在项目根目录执行  .\scripts\build.ps1

param(
    [string]$PythonExe = "D:\miniconda3\envs\fars\python.exe"
)

Set-Location $PSScriptRoot\..

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  IdeaSpark Build Script" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

# 1. Check pywebview (native window support)
Write-Host "`n[1/4] Checking pywebview..." -ForegroundColor Yellow
$webview = & $PythonExe -c "import webview; print('ok')" 2>$null
if ($webview -ne "ok") {
    Write-Host "  Installing pywebview..." -ForegroundColor Gray
    & $PythonExe -m pip install pywebview --quiet
} else {
    Write-Host "  pywebview installed" -ForegroundColor Green
}

# 2. Check PyInstaller
Write-Host "`n[2/4] Checking PyInstaller..." -ForegroundColor Yellow
$pyinst = & $PythonExe -c "import PyInstaller; print(PyInstaller.__version__)" 2>$null
if (-not $pyinst) {
    Write-Host "  Installing PyInstaller..." -ForegroundColor Gray
    & $PythonExe -m pip install pyinstaller --quiet
} else {
    Write-Host "  PyInstaller $pyinst installed" -ForegroundColor Green
}

# 3. Safety check: ensure .env is not in dist
Write-Host "`n[3/4] Safety check (API Key protection)..." -ForegroundColor Yellow
if (Test-Path "dist\IdeaSpark\.env") {
    Remove-Item "dist\IdeaSpark\.env" -Force
    Write-Host "  Removed residual .env file" -ForegroundColor Green
} else {
    Write-Host "  No .env found in dist" -ForegroundColor Green
}

# 4. Run PyInstaller
Write-Host "`n[4/4] Building (may take 3-10 minutes)..." -ForegroundColor Yellow
& $PythonExe -m PyInstaller ideaspark.spec --clean --noconfirm

if ($LASTEXITCODE -eq 0) {
    # Final safety check
    if (Test-Path "dist\IdeaSpark\.env") {
        Remove-Item "dist\IdeaSpark\.env" -Force
        Write-Host "  [SAFETY] Cleared .env from dist" -ForegroundColor Red
    }

    # Copy .env.example for users
    Copy-Item ".env.example" "dist\IdeaSpark\.env.example" -ErrorAction SilentlyContinue

    Write-Host "`n========================================" -ForegroundColor Green
    Write-Host "  Build SUCCESS!" -ForegroundColor Green
    Write-Host "  Output: dist\IdeaSpark\" -ForegroundColor Green
    Write-Host "  Executable: dist\IdeaSpark\IdeaSpark.exe" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Green
} else {
    Write-Host "Build FAILED. Check errors above." -ForegroundColor Red
    exit 1
}
