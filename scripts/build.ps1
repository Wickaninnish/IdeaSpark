# ============================================================
# IdeaSpark 一键打包脚本 (PowerShell)
# 用法：在项目根目录执行  .\scripts\build.ps1
# 调试模式： .\scripts\build.ps1 -Debug
# ============================================================

param(
    [string]$PythonExe = "",
    [switch]$Debug = $false       # 加上 -Debug 参数将开启控制台窗口，方便排查问题
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

# ── 辅助函数 ──────────────────────────────────────────────
function Write-Step([int]$n, [int]$total, [string]$msg) {
    Write-Host "`n[$n/$total] $msg" -ForegroundColor Yellow
}
function Write-Ok([string]$msg)   { Write-Host "  ✓ $msg" -ForegroundColor Green }
function Write-Warn([string]$msg) { Write-Host "  ⚠ $msg" -ForegroundColor DarkYellow }
function Write-Err([string]$msg)  { Write-Host "  ✗ $msg" -ForegroundColor Red }

# ── 0. 自动检测 Python 路径 ────────────────────────────────
if (-not $PythonExe) {
    # 优先使用 conda 环境中的 python
    $PythonExe = (Get-Command python -ErrorAction SilentlyContinue).Source
    if (-not $PythonExe) {
        Write-Err "未找到 Python，请通过 -PythonExe 参数指定路径"
        exit 1
    }
}

# 安全校验：排除 Windows Store 假壳
$realVersion = & $PythonExe --version 2>&1
if ($realVersion -notmatch "Python \d") {
    Write-Err "检测到的 Python 路径不可用（可能是 Windows Store 占位符）：$PythonExe"
    exit 1
}

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  IdeaSpark 打包脚本" -ForegroundColor Cyan
Write-Host "  Python: $PythonExe" -ForegroundColor Cyan
Write-Host "  版本:   $realVersion" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

$TOTAL_STEPS = 6

# 可选：如果需要调试构建（console=True），配置 spec 中的 DEBUG_BUILD = True
if ($Debug) {
    Write-Warn "调试模式：将修改 spec 中的 DEBUG_BUILD = True"
    $specContent = Get-Content "ideaspark.spec" -Raw
    $specContent = $specContent -replace "DEBUG_BUILD = False", "DEBUG_BUILD = True"
    Set-Content "ideaspark.spec" $specContent -Encoding UTF8
    Write-Warn "请在打包完成后手动将 spec 中 DEBUG_BUILD 改回 False"
}

# ── 1. 安装/验证依赖 ──────────────────────────────────────
Write-Step 1 $TOTAL_STEPS "安装运行时依赖..."
& $PythonExe -m pip install -r requirements.txt --quiet
if ($LASTEXITCODE -ne 0) { Write-Err "依赖安装失败"; exit 1 }
Write-Ok "运行时依赖就绪"

# 确保打包工具存在
$pyinstVer = & $PythonExe -c "import PyInstaller; print(PyInstaller.__version__)" 2>$null
if (-not $pyinstVer) {
    Write-Warn "PyInstaller 未安装，正在安装..."
    & $PythonExe -m pip install "pyinstaller>=6.0" --quiet
}
Write-Ok "PyInstaller $pyinstVer"

# 可选：安装 pywebview （已禁用，无需安装）
# 如需原生窗口模式，可解注该行并在 app.py 中重新启用 native=True
# & $PythonExe -m pip install pywebview --quiet

# ── 2. 检查必要文件 ───────────────────────────────────────
Write-Step 2 $TOTAL_STEPS "检查项目文件..."
$requiredFiles = @("ideaspark.spec", "run_gui.py", "requirements.txt", ".env.example")
foreach ($f in $requiredFiles) {
    if (-not (Test-Path $f)) {
        Write-Err "缺少必要文件: $f"
        exit 1
    }
}
if (-not (Test-Path "hooks\hook-torch.py")) {
    Write-Warn "hooks/hook-torch.py 不存在，torch 子模块排除可能失效"
}
Write-Ok "项目文件完整"

# ── 3. 清理旧构建 ────────────────────────────────────────
Write-Step 3 $TOTAL_STEPS "清理旧构建产物..."
if (Test-Path "build")  { Remove-Item "build" -Recurse -Force }
if (Test-Path "dist")   { Remove-Item "dist"  -Recurse -Force }
Write-Ok "清理完成"

# ── 4. 执行 PyInstaller 打包 ─────────────────────────────
Write-Step 4 $TOTAL_STEPS "PyInstaller 打包（可能需要 3-10 分钟）..."
& $PythonExe -m PyInstaller ideaspark.spec --clean --noconfirm
if ($LASTEXITCODE -ne 0) {
    Write-Err "打包失败，请检查上方错误信息"
    exit 1
}
Write-Ok "打包成功"

# ── 5. 复制运行时数据 + 安全检查 ─────────────────────────
Write-Step 5 $TOTAL_STEPS "复制运行时数据 & 安全检查..."

$distDir = "dist\IdeaSpark"

# 创建必要的空目录（exe 运行时会自动创建，但预建更友好）
foreach ($d in @("data", "data\vectordb", "data\papers", "data\checkpoints", "logs", "experiments")) {
    $target = Join-Path $distDir $d
    if (-not (Test-Path $target)) { New-Item $target -ItemType Directory -Force | Out-Null }
}

# 复制空白 .env.example 模板
Copy-Item ".env.example" "$distDir\.env" -Force -ErrorAction SilentlyContinue
Write-Ok "已复制 .env.example 模板"

# 【安全】确保 dist 目录中绝对没有 .env 文件（防止泄露 API Key）
if (Test-Path "$distDir\.env") {
    Remove-Item "$distDir\.env" -Force
    Write-Warn "已删除 dist 中的 .env 文件（防止 API Key 泄露）"
}
# 二次扫描：递归检查 dist 内是否有任何 .env
$leakedEnv = Get-ChildItem -Path "dist" -Filter ".env" -Recurse -ErrorAction SilentlyContinue
if ($leakedEnv) {
    foreach ($item in $leakedEnv) {
        Remove-Item $item.FullName -Force
        Write-Warn "已清除泄露的 .env: $($item.FullName)"
    }
}
Write-Ok "安全检查通过，无 API Key 泄露"

# ── 6. 输出摘要 ──────────────────────────────────────────
Write-Step 6 $TOTAL_STEPS "构建摘要..."

$exePath = "$distDir\IdeaSpark.exe"
if (Test-Path $exePath) {
    $exeSize = [math]::Round((Get-Item $exePath).Length / 1MB, 1)
    $distSize = [math]::Round(((Get-ChildItem $distDir -Recurse | Measure-Object -Property Length -Sum).Sum) / 1MB, 1)

    Write-Host "`n========================================" -ForegroundColor Green
    Write-Host "  构建成功！" -ForegroundColor Green
    Write-Host "  输出目录:   $distDir\" -ForegroundColor Green
    Write-Host "  可执行文件: $exePath" -ForegroundColor Green
    Write-Host "  EXE 大小:   ${exeSize} MB" -ForegroundColor Green
    Write-Host "  总体积:     ${distSize} MB" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Green
    Write-Host ""
    Write-Host "使用方法:" -ForegroundColor White
    Write-Host "  1. 将 dist\IdeaSpark 文件夹发送给用户" -ForegroundColor Gray
    Write-Host "  2. 用户双击 IdeaSpark.exe 即可运行" -ForegroundColor Gray
    Write-Host "  3. 首次运行在设置页填写 API Key——程序将自动弹开浏览器" -ForegroundColor Gray
    Write-Host ""
    if ($Debug) {
        Write-Warn "调试构建已完成，请将 ideaspark.spec 中的 DEBUG_BUILD 改回 False 再正式发布"
    }
} else {
    Write-Err "未找到 $exePath，打包可能未完成"
    exit 1
}
