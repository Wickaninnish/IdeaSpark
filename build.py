"""
IdeaSpark 一键打包脚本
用法: python build.py
调试模式: python build.py --debug
跳过模型预下载: python build.py --skip-model
"""

import re
import subprocess
import sys
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()
DIST_DIR = PROJECT_ROOT / "dist" / "IdeaSpark"
SPEC_FILE = PROJECT_ROOT / "ideaspark.spec"
MODELS_DIR = PROJECT_ROOT / "models"
DOWNLOAD_SCRIPT = PROJECT_ROOT / "scripts" / "download_model.py"


def run(cmd, desc=""):
    print(f"\n{'='*50}")
    print(f"  {desc}")
    print(f"{'='*50}")
    result = subprocess.run(cmd, shell=True, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        print(f"[ERROR] {desc} 失败，退出码: {result.returncode}")
        sys.exit(1)


def main():
    debug = "--debug" in sys.argv
    skip_model = "--skip-model" in sys.argv

    print("\n" + "=" * 50)
    print("  IdeaSpark 打包工具")
    print(f"  Python: {sys.executable}")
    print(f"  版本: {sys.version.split()[0]}")
    print(f"  模式: {'调试' if debug else '发布'}")
    print("=" * 50)

    # 1. 确保 PyInstaller 已安装
    run(f'"{sys.executable}" -m pip install pyinstaller>=6.0 -q', "安装/检查 PyInstaller")

    # 1.5 预下载本地 embedding 模型（打包内置，免用户下载）
    if skip_model:
        print("\n[SKIP] 根据 --skip-model 参数跳过模型预下载")
    else:
        if DOWNLOAD_SCRIPT.exists():
            run(
                f'"{sys.executable}" "{DOWNLOAD_SCRIPT}"',
                "预下载 embedding 模型（打包内置）",
            )
        else:
            print(f"[WARN] 未找到 {DOWNLOAD_SCRIPT}，跳过模型预下载")

    # 2. 如果调试模式，临时修改 spec
    if debug:
        content = SPEC_FILE.read_text(encoding="utf-8")
        content = content.replace("DEBUG_BUILD = False", "DEBUG_BUILD = True")
        SPEC_FILE.write_text(content, encoding="utf-8")
        print("[DEBUG] 已开启控制台窗口")

    # 3. 清理旧构建
    for d in ["build", "dist"]:
        p = PROJECT_ROOT / d
        if p.exists():
            shutil.rmtree(p)
            print(f"  已清理 {d}/")

    # 4. 执行打包
    run(f'"{sys.executable}" -m PyInstaller ideaspark.spec --clean --noconfirm',
        "PyInstaller 打包（约3-10分钟）")

    # 5. 创建运行时目录
    for d in ["data", "data/vectordb", "data/papers", "data/checkpoints", "logs", "experiments"]:
        (DIST_DIR / d).mkdir(parents=True, exist_ok=True)

    # 6. 安全检查：删除可能泄露的真实 .env
    for env_file in (PROJECT_ROOT / "dist").rglob(".env"):
        env_file.unlink()
        print(f"  [安全] 已删除: {env_file}")

    # 7. 生成空模板 .env（清洗占位符，用户无需重命名也无需手动清除占位值）
    env_example = PROJECT_ROOT / ".env.example"
    if env_example.exists():
        env_text = env_example.read_text(encoding="utf-8")
        # 清空形如 KEY=your_xxx_here 的占位符为 KEY=
        env_text = re.sub(r"=your_[^\r\n]*_here", "=", env_text)
        (DIST_DIR / ".env").write_text(env_text, encoding="utf-8")
        print("  已生成 .env（已清洗占位符）")

    # 8. 恢复 spec（如果调试模式改过）
    if debug:
        content = SPEC_FILE.read_text(encoding="utf-8")
        content = content.replace("DEBUG_BUILD = True", "DEBUG_BUILD = False")
        SPEC_FILE.write_text(content, encoding="utf-8")

    # 9. 输出结果
    exe_path = DIST_DIR / "IdeaSpark.exe"
    if exe_path.exists():
        exe_mb = exe_path.stat().st_size / 1024 / 1024
        total_mb = sum(f.stat().st_size for f in DIST_DIR.rglob("*") if f.is_file()) / 1024 / 1024
        print("\n" + "=" * 50)
        print("  打包成功！")
        print(f"  输出目录: {DIST_DIR}")
        print(f"  EXE 大小: {exe_mb:.1f} MB")
        print(f"  总体积:   {total_mb:.1f} MB")
        print("=" * 50)
        print("\n使用方法:")
        print("  1. 将 dist/IdeaSpark 文件夹发给用户")
        print("  2. 双击 IdeaSpark.exe 运行")
        print("  3. 首次运行在设置页填写 API Key")
    else:
        print("[ERROR] 未找到 IdeaSpark.exe，打包可能失败")
        sys.exit(1)


if __name__ == "__main__":
    main()

