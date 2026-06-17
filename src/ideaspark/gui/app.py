"""IdeaSpark GUI Application main entry point using NiceGUI."""

import sys
from pathlib import Path

from nicegui import app, ui

from ideaspark.gui.state import AppState
from ideaspark.gui.design_system import DesignSystem
from ideaspark.gui.components.header import create_header
from ideaspark.gui.components.sidebar import create_sidebar


# 全局样式：允许在 pywebview / Quasar 中选中并复制文本
# - Quasar 默认对很多组件设置了 user-select: none，导致无法选中正文
# - 这里将正文区域强制改为可选择，保留按钮/菜单等交互控件不可选
_GLOBAL_SELECTABLE_CSS = """
<style id="ideaspark-selectable">
  html, body, .nicegui-content, .q-page, .q-card,
  .q-card__section, .q-expansion-item, .q-expansion-item__container,
  .q-markdown, .q-tab-panel, .q-table, .q-table td, .q-table th,
  .q-list, .q-item, .q-item__section, .q-field__native,
  .nicegui-markdown, .nicegui-code, pre, code, p, span, div, label, li {
    -webkit-user-select: text !important;
    -moz-user-select: text !important;
    -ms-user-select: text !important;
    user-select: text !important;
    cursor: auto;
  }
  /* 交互控件保持不可选，避免干扰点击 */
  .q-btn, .q-btn *, .q-tab, .q-tab *, .q-tabs,
  .q-toolbar, .q-toolbar *, .q-drawer .q-item,
  .q-menu .q-item, .q-badge, .q-chip {
    -webkit-user-select: none !important;
    -moz-user-select: none !important;
    -ms-user-select: none !important;
    user-select: none !important;
  }
  /* 输入框保持可选 */
  input, textarea {
    -webkit-user-select: text !important;
    user-select: text !important;
  }
  /* 导航按钮统一样式：对齐 + 固定高度 */
  .nav-btn {
    min-height: 42px !important;
    height: 42px !important;
    padding: 0 12px !important;
    border-radius: 8px !important;
  }
  .nav-btn .q-btn__content {
    justify-content: flex-start !important;
    width: 100% !important;
    gap: 12px !important;
  }
  .nav-btn .q-icon {
    font-size: 20px !important;
    width: 24px !important;
    text-align: center !important;
  }
  .nav-btn-active {
    border-left: 3px solid var(--q-primary) !important;
  }
</style>
"""


def setup_app_state() -> AppState:
    """Initialize and return the application state."""
    state = AppState()
    app.storage.user["app_state"] = state
    return state


def create_layout(page_content, current_path="/"):
    """Create the main layout with header and sidebar."""
    # Register the brand palette from the single source of truth (DesignSystem
    # tokens) so Quasar's `color=primary/secondary/...` props and the `text-primary`
    # / `bg-primary` utility classes resolve to the design-system values instead of
    # scattered hardcoded hex literals.
    ui.colors(
        primary=DesignSystem.COLORS["primary"],
        secondary=DesignSystem.COLORS["secondary"],
        accent=DesignSystem.COLORS["accent"],
        positive=DesignSystem.COLORS["success"],
        negative=DesignSystem.COLORS["error"],
        warning=DesignSystem.COLORS["warning"],
        info=DesignSystem.COLORS["info"],
    )
    # 全局注入可复制样式（每个页面都调用 create_layout，确保在 native 模式下生效）
    ui.add_head_html(_GLOBAL_SELECTABLE_CSS)
    create_header(current_path=current_path)
    create_sidebar(current_path=current_path)
    
    # Main content area with responsive padding
    with ui.column().classes("w-full max-w-6xl mx-auto p-4 sm:p-6 md:p-8").props("aria-label='主内容区域'"):
        page_content()


@ui.page("/")
def home_page():
    """Home page - Research direction input."""
    def content():
        from ideaspark.gui.pages.home import create_home_content
        create_home_content()
    
    create_layout(content, current_path="/")


@ui.page("/progress")
def progress_page():
    """Progress page - Show workflow execution progress."""
    def content():
        from ideaspark.gui.pages.progress import ProgressPage
        ProgressPage()
    
    create_layout(content, current_path="/progress")


@ui.page("/results")
def results_page():
    """Results page - Show research outputs."""
    def content():
        from ideaspark.gui.pages.results import ResultsPage
        ResultsPage()

    create_layout(content, current_path="/results")


@ui.page("/dashboard")
def dashboard_page():
    """Dashboard page - Feedback & idea-quality overview."""
    def content():
        from ideaspark.gui.pages.dashboard import DashboardPage
        DashboardPage()

    create_layout(content, current_path="/dashboard")


@ui.page("/settings")
def settings_page():
    """Settings page - Configure API keys and paths."""
    def content():
        from ideaspark.gui.pages.settings import SettingsPage
        SettingsPage()
    
    create_layout(content, current_path="/settings")


def _resolve_assets_dir() -> Path | None:
    """Locate assets dir both in dev mode and PyInstaller frozen mode."""
    meipass = getattr(sys, "_MEIPASS", None)
    candidates = []
    if meipass:
        candidates.append(Path(meipass) / "assets")
    here = Path(__file__).resolve()
    candidates.append(here.parents[3] / "assets")
    candidates.append(Path(sys.executable).parent / "assets")
    for p in candidates:
        if p.exists():
            return p
    return None


def _apply_native_icon(assets_dir: Path | None) -> None:
    """强制给 pywebview 窗口设置自定义图标（Windows）。

    已知：
      * pywebview 的 create_window() 不带 icon 参数
      * NiceGUI native=True 会 spawn 子进程跑 uvicorn，pywebview 窗口在主进程
      * 任何窗口创建前必须设 AppUserModelID，否则任务栏会合并到 python.exe
    做法：
      1) SetCurrentProcessExplicitAppUserModelID 把本进程标识为独立应用
      2) 后台线程循环按窗口标题查找 pywebview 主窗口，
         对 ICON_SMALL / ICON_BIG 双发 WM_SETICON。
    """
    if assets_dir is None:
        return
    ico_path = assets_dir / "icon.ico"
    if not ico_path.exists() or sys.platform != "win32":
        return

    # (a) 独立 AppUserModelID（窗口创建前必须先设）
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("IdeaSpark.Desktop.1")
    except Exception:
        pass

    # (b) 后台线程：持续扫描窗口并刷新图标
    def worker() -> None:
        import ctypes
        import time
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        IMAGE_ICON = 1
        LR_LOADFROMFILE = 0x00000010
        LR_DEFAULTSIZE = 0x00000040
        WM_SETICON = 0x0080
        ICON_SMALL = 0
        ICON_BIG = 1

        def _load(size: int) -> int:
            return user32.LoadImageW(
                None, str(ico_path), IMAGE_ICON, size, size,
                LR_LOADFROMFILE | LR_DEFAULTSIZE,
            )

        hicon_s = _load(16)
        hicon_b = _load(32)
        if not hicon_s and not hicon_b:
            return

        EnumProc = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
        title_key = "IdeaSpark"
        done: set[int] = set()

        def _cb(hwnd, _lparam):
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length == 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            if title_key in buf.value:
                if hicon_s:
                    user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, hicon_s)
                if hicon_b:
                    user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, hicon_b)
                done.add(hwnd)
            return True

        # 守护 180s：初期密集扫描（每 300ms），找到后降频刷新（每 1.5s）
        # 解决 pywebview / Edge WebView2 加载页面后会把图标覆盖回默认的问题
        import time as _t
        t0 = _t.time()
        while _t.time() - t0 < 180:
            user32.EnumWindows(EnumProc(_cb), 0)
            _t.sleep(0.3 if not done else 1.5)

    try:
        import threading
        threading.Thread(target=worker, daemon=True).start()
    except Exception:
        pass


def _resolve_favicon() -> str:
    """Locate favicon.png both in dev mode and PyInstaller frozen mode."""
    candidates = []
    # PyInstaller 冻结后的资源根
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "assets" / "favicon.png")
    # 开发模式：项目根/assets
    here = Path(__file__).resolve()
    project_root = here.parents[3]  # src/ideaspark/gui/app.py -> project root
    candidates.append(project_root / "assets" / "favicon.png")
    # exe 同级目录
    candidates.append(Path(sys.executable).parent / "assets" / "favicon.png")
    for p in candidates:
        if p.exists():
            return str(p)
    return "🔬"  # 兑底 emoji


def main():
    """Main entry point for IdeaSpark GUI application."""
    # Ensure data directories exist
    from ideaspark.config.settings import get_settings
    settings = get_settings()
    settings.ensure_directories()

    # 挂载品牌资源为 /assets/*（供 header 等组件使用）
    assets_dir = _resolve_assets_dir()
    if assets_dir is not None:
        app.add_static_files("/assets", str(assets_dir))

    # 给 pywebview 窗口设置图标（开发模式下避免显示 python.exe 默认图标）
    _apply_native_icon(assets_dir)

    # Configure NiceGUI - native mode for desktop app experience
    ui.run(
        title="IdeaSpark - 遥感深度学习研究助手",
        favicon=_resolve_favicon(),
        port=8088,
        reload=False,
        show=True,
        native=True,
        window_size=(1280, 800),
        storage_secret="ideaspark_secret_key_2024",
    )


if __name__ in {"__main__", "__mp_main__"}:
    main()
