# -*- mode: python ; coding: utf-8 -*-
"""
IdeaSpark PyInstaller Spec File
打包时会自动排除 .env 文件，用户需在运行目录自行放置 .env（或通过软件设置页填写 API Key）
"""

import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

project_root = Path(SPECPATH)
src_path = project_root / "src"

# ── 收集数据文件 ──────────────────────────────────────────────────────────────
datas = []

# NiceGUI 静态资源（必须打包，否则界面白屏）
try:
    import nicegui
    nicegui_path = Path(nicegui.__file__).parent
    datas += [(str(nicegui_path), "nicegui")]
except ImportError:
    pass

# Prompt YAML 模板文件
datas += [(str(src_path / "ideaspark" / "config" / "prompts"), "ideaspark/config/prompts")]

# 注意：.env 文件【不】打包，避免 API Key 泄露
# 用户在 exe 同目录放置 .env 或通过设置页配置

# ── 隐式导入 ─────────────────────────────────────────────────────────────────
hiddenimports = [
    # NiceGUI
    "nicegui",
    "nicegui.elements",
    "nicegui.storage",
    # LangGraph / LangChain
    "langgraph",
    "langchain",
    "langchain_core",
    # Pydantic
    "pydantic",
    "pydantic_settings",
    # ChromaDB
    "chromadb",
    "chromadb.api",
    "chromadb.db.impl.sqlite",
    # Sentence Transformers
    "sentence_transformers",
    "torch",
    # HTTP
    "httpx",
    "tenacity",
    # Misc
    "yaml",
    "dotenv",
    "rich",
    "typer",
]

# 收集 ideaspark 包的所有子模块
hiddenimports += collect_submodules("ideaspark")

# ── 分析 ─────────────────────────────────────────────────────────────────────
a = Analysis(
    [str(project_root / "run_gui.py")],
    pathex=[str(src_path)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "pytest",
        "mypy",
        "ruff",
        "IPython",
        "jupyter",
        "matplotlib",
        "tkinter",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=None,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=None)

# ── 单文件夹模式（推荐，启动更快，便于用户放置 .env）────────────────────────
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="IdeaSpark",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,          # 不显示黑色控制台窗口
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,              # 可替换为 ICO 文件路径，如 "assets/icon.ico"
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="IdeaSpark",
)
