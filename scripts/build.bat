@echo off
REM ============================================================
REM IdeaSpark 一键打包脚本 (Windows Batch)
REM 用法：在项目根目录执行  scripts\build.bat
REM ============================================================
setlocal enabledelayedexpansion

REM 切换到项目根目录
cd /d "%~dp0\.."

echo ========================================
echo   IdeaSpark 打包脚本 (Batch)
echo ========================================
echo.

set TOTAL=6

REM ── 1. 检查 Python 环境 ─────────────────────────────────
echo [1/%TOTAL%] 检查 Python 环境...
python --version >nul 2>&1
if errorlevel 1 (
    echo   [ERR] 未找到 Python，请安装 Python 3.11+ 并加入 PATH
    exit /b 1
)
for /f "tokens=*" %%v in ('python --version 2^>^&1') do set PYVER=%%v
echo   OK: %PYVER%

REM 安装运行时依赖
echo   安装运行时依赖...
python -m pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo   [ERR] 依赖安装失败
    exit /b 1
)

REM 确保 PyInstaller 存在
python -c "import PyInstaller" >nul 2>&1
if errorlevel 1 (
    echo   PyInstaller 未安装，正在安装...
    python -m pip install "pyinstaller>=6.0" --quiet
)
echo   OK: PyInstaller 就绪

REM ── 2. 检查必要文件 ────────────────────────────────────
echo.
echo [2/%TOTAL%] 检查项目文件...
for %%f in (ideaspark.spec run_gui.py requirements.txt .env.example) do (
    if not exist "%%f" (
        echo   [ERR] 缺少必要文件: %%f
        exit /b 1
    )
)
echo   OK: 项目文件完整

REM ── 3. 清理旧构建 ─────────────────────────────────────
echo.
echo [3/%TOTAL%] 清理旧构建产物...
if exist "build" rmdir /s /q "build"
if exist "dist"  rmdir /s /q "dist"
echo   OK: 清理完成

REM ── 4. 执行 PyInstaller 打包 ──────────────────────────
echo.
echo [4/%TOTAL%] PyInstaller 打包（可能需要 3-10 分钟）...
python -m PyInstaller ideaspark.spec --clean --noconfirm
if errorlevel 1 (
    echo.
    echo   [ERR] 打包失败，请检查上方错误信息
    exit /b 1
)
echo   OK: 打包成功

REM ── 5. 复制运行时数据 + 安全检查 ──────────────────────
echo.
echo [5/%TOTAL%] 复制运行时数据 ^& 安全检查...

set DIST=dist\IdeaSpark

REM 创建必要空目录
for %%d in (data data\vectordb data\papers data\checkpoints logs experiments) do (
    if not exist "%DIST%\%%d" mkdir "%DIST%\%%d"
)

REM 复制空白 .env.example
if exist ".env.example" copy /y ".env.example" "%DIST%\.env.example" >nul
echo   OK: 已复制 .env.example 模板

REM 安全检查：确保无 .env 泄露
if exist "%DIST%\.env" (
    del /f /q "%DIST%\.env"
    echo   [WARN] 已删除 dist 中的 .env 文件（防止 API Key 泄露）
)
echo   OK: 安全检查通过

REM ── 6. 输出摘要 ───────────────────────────────────────
echo.
echo [6/%TOTAL%] 构建摘要...
echo.

if exist "%DIST%\IdeaSpark.exe" (
    echo ========================================
    echo   构建成功！
    echo   输出目录:   %DIST%\
    echo   可执行文件: %DIST%\IdeaSpark.exe
    echo ========================================
    echo.
    echo 使用方法:
    echo   1. 将 dist\IdeaSpark 文件夹发送给用户
    echo   2. 用户双击 IdeaSpark.exe 即可运行
    echo   3. 首次运行在设置页填写 API Key
    echo.
) else (
    echo   [ERR] 未找到 IdeaSpark.exe，打包可能未完成
    exit /b 1
)

endlocal
