#!/usr/bin/env bash
# ============================================================
# IdeaSpark 一键打包脚本 (Linux / macOS)
# 用法：在项目根目录执行  bash scripts/build.sh
# ============================================================
set -euo pipefail

# 切换到项目根目录
cd "$(dirname "$0")/.."

# ── 辅助函数 ──────────────────────────────────────────────
TOTAL=6
step()  { echo -e "\n[\033[33m$1/$TOTAL\033[0m] $2"; }
ok()    { echo -e "  \033[32m✓ $1\033[0m"; }
warn()  { echo -e "  \033[33m⚠ $1\033[0m"; }
err()   { echo -e "  \033[31m✗ $1\033[0m"; exit 1; }

echo "========================================"
echo "  IdeaSpark 打包脚本"
echo "========================================"

# ── 1. 检查 Python 环境 & 安装依赖 ───────────────────────
step 1 "检查 Python 环境 & 安装依赖..."

PYTHON=${PYTHON:-python3}
if ! command -v "$PYTHON" &>/dev/null; then
    err "未找到 $PYTHON，请安装 Python 3.11+"
fi
PYVER=$($PYTHON --version 2>&1)
echo "  Python: $PYTHON ($PYVER)"

$PYTHON -m pip install -r requirements.txt --quiet
ok "运行时依赖就绪"

# 确保 PyInstaller 存在
if ! $PYTHON -c "import PyInstaller" &>/dev/null; then
    warn "PyInstaller 未安装，正在安装..."
    $PYTHON -m pip install "pyinstaller>=6.0" --quiet
fi
ok "PyInstaller 就绪"

# ── 2. 检查必要文件 ──────────────────────────────────────
step 2 "检查项目文件..."
for f in ideaspark.spec run_gui.py requirements.txt .env.example; do
    [ -f "$f" ] || err "缺少必要文件: $f"
done
[ -f "hooks/hook-torch.py" ] || warn "hooks/hook-torch.py 不存在"
ok "项目文件完整"

# ── 3. 清理旧构建 ───────────────────────────────────────
step 3 "清理旧构建产物..."
rm -rf build dist
ok "清理完成"

# ── 4. 执行 PyInstaller 打包 ────────────────────────────
step 4 "PyInstaller 打包（可能需要 3-10 分钟）..."
$PYTHON -m PyInstaller ideaspark.spec --clean --noconfirm
ok "打包成功"

# ── 5. 复制运行时数据 + 安全检查 ────────────────────────
step 5 "复制运行时数据 & 安全检查..."

DIST="dist/IdeaSpark"

# 创建必要空目录
for d in data data/vectordb data/papers data/checkpoints logs experiments; do
    mkdir -p "$DIST/$d"
done

# 复制空白 .env.example
cp -f .env.example "$DIST/.env.example" 2>/dev/null || true
ok "已复制 .env.example 模板"

# 安全检查：确保无 .env 泄露
if [ -f "$DIST/.env" ]; then
    rm -f "$DIST/.env"
    warn "已删除 dist 中的 .env 文件（防止 API Key 泄露）"
fi
# 递归扫描
find dist -name ".env" -type f -exec rm -f {} \; 2>/dev/null || true
ok "安全检查通过，无 API Key 泄露"

# ── 6. 输出摘要 ─────────────────────────────────────────
step 6 "构建摘要..."

EXE="$DIST/IdeaSpark"
if [ -f "$EXE" ]; then
    EXE_SIZE=$(du -sh "$EXE" | cut -f1)
    DIST_SIZE=$(du -sh "$DIST" | cut -f1)

    echo ""
    echo "========================================"
    echo "  构建成功！"
    echo "  输出目录:   $DIST/"
    echo "  可执行文件: $EXE"
    echo "  EXE 大小:   $EXE_SIZE"
    echo "  总体积:     $DIST_SIZE"
    echo "========================================"
    echo ""
    echo "使用方法:"
    echo "  1. 将 dist/IdeaSpark 文件夹发送给用户"
    echo "  2. 用户运行 ./IdeaSpark"
    echo "  3. 首次运行在设置页填写 API Key"
    echo ""
else
    err "未找到 $EXE，打包可能未完成"
fi
