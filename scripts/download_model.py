"""
预下载 sentence-transformers 本地模型，供 PyInstaller 打包内置使用。

用法:
    python scripts/download_model.py                # 下载默认模型
    python scripts/download_model.py --force        # 强制重新下载
    python scripts/download_model.py --model xxx    # 指定其他模型名

输出目录:
    <project_root>/models/<model_name>/

打包时由 ideaspark.spec 将该目录作为 datas 一并打入发行包，
运行时 VectorStore 会优先使用内置模型，缺失时回落到在线下载。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "all-MiniLM-L6-v2"


def _sanitize(model_name: str) -> str:
    """把模型名里不适合做目录名的字符替换掉（如 namespace/model → namespace__model）。"""
    return model_name.replace("/", "__").replace("\\", "__")


def download_model(model_name: str, force: bool = False) -> Path:
    """下载模型并保存到 <project_root>/models/<sanitized>/ 。"""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        print(
            "[ERROR] 未安装 sentence-transformers。请先执行: "
            "pip install -r requirements.txt",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    target_dir = PROJECT_ROOT / "models" / _sanitize(model_name)

    # 已存在且非强制：判断是否可用
    if target_dir.exists() and not force:
        # 粗略判断: 至少包含 config 文件 + 一个权重文件
        has_config = (target_dir / "config.json").exists() or (
            target_dir / "modules.json"
        ).exists()
        weights = list(target_dir.rglob("pytorch_model.bin")) + list(
            target_dir.rglob("model.safetensors")
        )
        if has_config and weights:
            print(f"[OK] 模型已存在: {target_dir}")
            print("     如需重新下载请加 --force")
            return target_dir
        print(f"[WARN] {target_dir} 存在但文件不完整，将重新下载")
        shutil.rmtree(target_dir, ignore_errors=True)

    if force and target_dir.exists():
        shutil.rmtree(target_dir, ignore_errors=True)

    target_dir.mkdir(parents=True, exist_ok=True)

    print(f"[..] 正在下载模型: {model_name}")
    print("     首次下载约需 1-5 分钟，视网络速度而定 ...")
    model = SentenceTransformer(model_name)
    model.save(str(target_dir))
    print(f"[OK] 已保存到: {target_dir}")

    # 展示大小
    size_mb = sum(
        f.stat().st_size for f in target_dir.rglob("*") if f.is_file()
    ) / 1024 / 1024
    print(f"     模型体积: {size_mb:.1f} MB")
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="预下载 IdeaSpark 本地 embedding 模型")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"sentence-transformers 模型名 (默认: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="强制重新下载，即使目标目录已存在",
    )
    args = parser.parse_args()
    download_model(args.model, force=args.force)


if __name__ == "__main__":
    main()
