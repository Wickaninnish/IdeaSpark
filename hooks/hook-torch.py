# PyInstaller hook for torch
# 设计原则：完整收集 torch 包的所有子模块。以往为了瘦身排除了不少 torch.distributed.*
# 和 torch.utils.* 子包，被验证会在运行时报 ModuleNotFoundError（torch 内部多处
# 动态 import）。现改为“全部收集”策略，只接受体积代价，换取运行时稳定。

from PyInstaller.utils.hooks import collect_submodules

# 收集整个 torch 包下的所有子模块（不做任何过滤）
hiddenimports = collect_submodules("torch")

# 不再排除任何 torch 子模块（避免运行时 ImportError / ModuleNotFoundError）
excludedimports = []

# ─────────────────────────────────────────────────────────────────────────────
# 关键：让整个 torch 包及其子模块同时打包 .pyc + .py 源文件
#
# torch 内部多个模块（torch._export.config / torch.fx.experimental._config /
# torch._inductor.config / torch.utils._config_module 等）会在导入期调用
# `inspect.getsource()` 读取自身源码用于解析 @compile_ignored 等注释。
# PyInstaller 默认只打 .pyc 到 PYZ，没有 .py 源文件，linecache 找不到
# 会抛 `OSError: could not get source code`。
#
# 在 hook 文件中设置 module_collection_mode 是最可靠的方式：PyInstaller
# 会对该 hook 对应的整包（torch）及其所有子模块强制应用 pyz+py 模式。
# 这比在 spec 的 Analysis(module_collection_mode=...) 中按包名匹配更可靠。
# ─────────────────────────────────────────────────────────────────────────────
module_collection_mode = "pyz+py"

