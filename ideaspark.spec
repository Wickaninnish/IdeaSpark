# -*- mode: python ; coding: utf-8 -*-
"""
IdeaSpark PyInstaller Spec File
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
打包为 dist/IdeaSpark/ 单文件夹（用户在 exe 同目录放置 .env 或通过 GUI 设置页填写 API Key）
.env 文件【不】打包，避免 API Key 泄露
"""

import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

# ── 路径 ──────────────────────────────────────────────────────────────────────
project_root = Path(SPECPATH)
src_path = project_root / "src"

# ── 数据文件收集 ──────────────────────────────────────────────────────────────
datas = []

# 1) NiceGUI 静态资源（JS/CSS/字体等 —— 缺少会白屏）
try:
    import nicegui
    nicegui_path = Path(nicegui.__file__).parent
    datas += [(str(nicegui_path), "nicegui")]
except ImportError:
    print("[WARN] nicegui not found, GUI will not render correctly")

# 2) Prompt YAML 模板
prompts_dir = src_path / "ideaspark" / "config" / "prompts"
if prompts_dir.exists():
    datas += [(str(prompts_dir), "ideaspark/config/prompts")]

# 3) 内置目录数据（catalogs: baselines.json, datasets.json）
catalogs_dir = project_root / "data" / "catalogs"
if catalogs_dir.exists():
    datas += [(str(catalogs_dir), "data/catalogs")]

# 4) 内置学科配置与痛点字典（如果存在）
for json_name in ("disciplines.json", "painpoint_dict.json"):
    json_path = project_root / "data" / json_name
    if json_path.exists():
        datas += [(str(json_path), "data")]

# 4.5) 品牌资源（logo / favicon / icon）
assets_dir = project_root / "assets"
if assets_dir.exists():
    datas += [(str(assets_dir), "assets")]

# 5) 内置本地 embedding 模型（打包前由 scripts/download_model.py 预下载）
#    运行时 vectorstore.resolve_embedding_model() 会优先使用 sys._MEIPASS/models/<name>/
#    找不到则回落到 HuggingFace 在线下载（需用户联网）。
models_root = project_root / "models"
if models_root.exists() and any(models_root.iterdir()):
    for model_subdir in models_root.iterdir():
        if model_subdir.is_dir() and any(model_subdir.iterdir()):
            datas += [(str(model_subdir), f"models/{model_subdir.name}")]
            print(f"[INFO] Bundling local model: {model_subdir.name}")
else:
    print(
        "[WARN] models/ 目录为空或不存在。\n"
        "       发行包将不内置 embedding 模型，首次运行时需联网下载。\n"
        "       如需内置，请先执行: python scripts/download_model.py"
    )

# 注意：.env 文件 绝对不 打包，避免 API Key 泄露
# 用户在 exe 同目录放置 .env 或通过设置页配置

# ── 隐式导入 ─────────────────────────────────────────────────────────────────
hiddenimports = [
    # --- NiceGUI ---
    "nicegui",
    "nicegui.elements",
    "nicegui.storage",
    "nicegui.ui",

    # --- LangGraph / LangChain ---
    "langgraph",
    "langgraph.graph",
    "langgraph.graph.state",
    "langchain",
    "langchain_core",
    "langchain_core.messages",
    "langchain_core.runnables",

    # --- Pydantic ---
    "pydantic",
    "pydantic_settings",

    # --- ChromaDB（含 SQLite 后端 + 嵌入函数） ---
    "chromadb",
    "chromadb.api",
    "chromadb.api.client",
    "chromadb.config",
    "chromadb.db.impl",
    "chromadb.db.impl.sqlite",
    "chromadb.utils.embedding_functions",
    "chromadb.telemetry.posthog",

    # --- Sentence Transformers ---
    "sentence_transformers",

    # --- torch（核心；子模块由 hook-torch.py 裁剪） ---
    "torch",
    # torch 主包 __init__.py 会执行 `from torch import distributed`，必须保留根模块
    "torch.distributed",
    # torch.distributed.rpc 运行时被 sentence_transformers/torch 内部引用，必须保留
    "torch.distributed.rpc",
    # torch.package 被 torch 主包内部引用，排除会报 No module named 'torch.package'
    "torch.package",
    # torch.testing 被 torch 主包内部引用，排除会报 No module named 'torch.testing'
    "torch.testing",
    # torch.cuda.nccl 被 torch.cuda/__init__.py 内部 `from . import nccl` 引用，必须保留
    "torch.cuda.nccl",
    # torch.distributed.algorithms 被 torch.distributed 内部引用，必须保留
    "torch.distributed.algorithms",
    # torch.jit / torch.fx / torch.compiler / torch.export / torch._dynamo 被
    # torch.distributions / torch.functional 等主包内部引用，不能排除
    "torch.jit",
    "torch.fx",
    "torch.compiler",
    "torch.export",
    "torch._dynamo",
    # torch.profiler 被 torch/__init__.py `from torch import profiler` 引用，必须保留
    "torch.profiler",
    # torch.ao 被 torch/__init__.py `from torch import ao` 引用，必须保留
    "torch.ao",

    # --- ONNX Runtime（ChromaDB 默认 embedding 依赖） ---
    "onnxruntime",

    # --- HTTP / 网络 ---
    "httpx",
    "httpx._transports",
    "httpx._transports.default",
    "anyio",
    "anyio._backends",
    "anyio._backends._asyncio",
    "sniffio",

    # --- 重试 / 异步 ---
    "tenacity",
    "asyncio",

    # --- 四层知识架构新增依赖 ---
    "arxiv",
    "feedparser",
    "duckduckgo_search",
    "trafilatura",
    "courlan",
    "htmldate",
    "justext",

    # --- 序列化 / 配置 ---
    "yaml",
    "dotenv",
    "json",

    # --- CLI / Rich ---
    "rich",
    "rich.console",
    "rich.logging",
    "typer",
    "typer.core",
    "click",

    # --- PDF ---
    "fitz",
    "pymupdf",

    # webview/pywebview - native window mode
    "webview",

    # --- pkg_resources 运行时依赖（PyInstaller pyi_rth_pkgres 会强制导入 pkg_resources）---
    # pkg_resources 新版依赖 jaraco.* / more_itertools / platformdirs，
    # 如果被排除会在启动时抛 ModuleNotFoundError: No module named 'jaraco'
    "pkg_resources",
    "pkg_resources.extern",
    "pkg_resources._vendor",
    "jaraco",
    "jaraco.text",
    "jaraco.functools",
    "jaraco.context",
    "jaraco.collections",
    "more_itertools",
    "platformdirs",
    "importlib_resources",
    "zipp",
]

# 收集 ideaspark 所有子模块（保证动态 import 不遗漏）
hiddenimports += collect_submodules("ideaspark")

# ChromaDB 0.5+ 使用 pkgutil.iter_modules 动态加载 embedding_functions 子模块，
# PyInstaller 冻结后 iter_modules 扫描不到，需显式收集
hiddenimports += collect_submodules("chromadb.utils.embedding_functions")

# torch 内部动态引用的子包：显式收集全部子模块，避免运行时 ModuleNotFoundError
# - torch.distributed.algorithms：被 torch.nn.parallel.distributed 引用（join / ddp_comm_hooks 等）
# - torch.distributed.rpc：被 sentence_transformers / torch 内部引用
# - torch.testing：被 torch 主包初始化引用
hiddenimports += collect_submodules("torch.distributed.algorithms")
hiddenimports += collect_submodules("torch.distributed.rpc")
hiddenimports += collect_submodules("torch.testing")
# torch.jit / torch.fx 含大量子模块动态加载，显式收集以免 ModuleNotFoundError
hiddenimports += collect_submodules("torch.jit")
hiddenimports += collect_submodules("torch.fx")

# ── 排除列表（瘦身） ─────────────────────────────────────────────────────────
excludes = [
    # 开发/测试工具
    "pytest", "pytest_asyncio", "_pytest",
    "mypy", "ruff",
    "IPython", "ipykernel", "ipywidgets",
    "jupyter", "jupyter_core", "jupyter_client", "notebook",
    "sphinx",

    # 可视化库（业务未引用且非 ML 必需）
    "matplotlib", "matplotlib.backends",
    "tensorboard", "tensorboardX",
    # 其他 GUI 框架（项目使用 NiceGUI）
    "PyQt5", "PyQt6", "PySide2", "PySide6",

    # 打包安装器（运行时不需要；setuptools 不能排除 —— pyi_rth_pkgres 需要）
    "distutils", "pip",

    # ── 以下所有“瘦身的排除”都被验证会引发运行时报错，全部取消 ──
    # - scipy / sympy：sentence_transformers / torch.fx 运行时引用
    # - numpy.f2py：scipy._lib.array_api_compat 会在 import 时访问 numpy.f2py
    # - pandas / PIL / cv2：business deps 可能间接引用，不再决斗
    # - torch.distributed.* / torch.utils.* / torch.onnx：torch 内部多处动态 import
]

# torch 内部多个 config 模块（torch.fx.experimental._config / torch._inductor.config / ...）
# 会调用 inspect.getsource() 读取自身源码来解析注释。PyInstaller 默认只打 .pyc，
# 会报 OSError: could not get source code。需以 "pyz+py" 模式同时保留 .py 源码。
#
# 为避免反复出现新的 could not get source code，直接对整个 torch 包启用 pyz+py，
# 代价是产物体积增加几十 MB，但能一劳永逸地解决 torch 各种内部 inspect.getsource 调用。
module_collection_mode = {
    "torch": "pyz+py",
}

# ── Analysis ─────────────────────────────────────────────────────────────────
a = Analysis(
    [str(project_root / "run_gui.py")],
    pathex=[str(src_path)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[str(project_root / "hooks")],      # ← 自定义 hook 目录
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=None,
    noarchive=False,
    module_collection_mode=module_collection_mode,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=None)

# ── EXE（单文件夹模式，便于用户放置 .env） ───────────────────────────────────
# ── 调试模式开关 ─────────────────────────────────────────────────────────────
# 正式发布时：DEBUG_BUILD = False（无控制台窗口，用户体验好）
# 排查问题时：DEBUG_BUILD = False（显示控制台，可看到完整错误信息）
DEBUG_BUILD = False

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="IdeaSpark",
    debug=DEBUG_BUILD,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=DEBUG_BUILD,        # True=显示控制台（调试）/ False=无控制台（发布）
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(project_root / "assets" / "icon.ico") if (project_root / "assets" / "icon.ico").exists() else None,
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
